#include "core/os.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <shellapi.h>
#else
#  include <cerrno>
#  include <csignal>
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <poll.h>
#  include <spawn.h>
#  include <sys/wait.h>
#  include <unistd.h>
extern char** environ;
#endif

namespace tela::os {
namespace {

namespace fs = std::filesystem;

#ifndef _WIN32
bool make_cloexec_pipe(int fds[2]) noexcept {
  if (::pipe(fds) != 0) return false;
  if (::fcntl(fds[0], F_SETFD, FD_CLOEXEC) != 0 || ::fcntl(fds[1], F_SETFD, FD_CLOEXEC) != 0) {
    ::close(fds[0]);
    ::close(fds[1]);
    fds[0] = fds[1] = -1;
    return false;
  }
  return true;
}

void ignore_sigpipe_once() noexcept {
  static std::once_flag once;
  std::call_once(once, [] { std::signal(SIGPIPE, SIG_IGN); });
}
#else
std::wstring utf8_to_wide(std::string_view s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) throw std::runtime_error("os: MultiByteToWideChar failed");
  std::wstring out(static_cast<std::size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
  return out;
}

std::string wide_to_utf8(std::wstring_view s) {
  if (s.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0, nullptr, nullptr);
  if (n <= 0) throw std::runtime_error("os: WideCharToMultiByte failed");
  std::string out(static_cast<std::size_t>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n, nullptr, nullptr);
  return out;
}

std::wstring win_env_wide(const wchar_t* name) {
  DWORD cap = GetEnvironmentVariableW(name, nullptr, 0);
  while (cap > 0) {
    std::wstring out(static_cast<std::size_t>(cap), L'\0');
    const DWORD got = GetEnvironmentVariableW(name, out.data(), cap);
    if (got == 0) return {};
    if (got < cap) {
      out.resize(got);
      return out;
    }
    cap = got;
  }
  return {};
}

std::wstring quote_win_arg(const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
  std::wstring out = L"\"";
  for (std::size_t i = 0; i < arg.size();) {
    std::size_t slashes = 0;
    while (i < arg.size() && arg[i] == L'\\') ++slashes, ++i;
    if (i == arg.size()) {
      out.append(slashes * 2, L'\\');
      break;
    }
    if (arg[i] == L'"') {
      out.append(slashes * 2 + 1, L'\\');
      out.push_back(L'"');
    } else {
      out.append(slashes, L'\\');
      out.push_back(arg[i]);
    }
    ++i;
  }
  out.push_back(L'"');
  return out;
}
#endif

}

Process::Process(const std::vector<std::string>& args, bool pipe_stdin, bool pipe_stdout, bool merge_stderr) {
  if (args.empty()) throw std::invalid_argument("os::Process: empty args");
  name_ = args[0];
#ifdef _WIN32
  std::wstring cmdline;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i > 0) cmdline.push_back(L' ');
    cmdline += quote_win_arg(utf8_to_wide(args[i]));
  }
  SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  HANDLE in_rd = nullptr, in_wr = nullptr, out_rd = nullptr, out_wr = nullptr;
  auto close_all = [&] {
    for (HANDLE h : {in_rd, in_wr, out_rd, out_wr})
      if (h) CloseHandle(h);
  };
  if (pipe_stdin) {
    if (!CreatePipe(&in_rd, &in_wr, &sa, 0)) throw std::runtime_error(name_ + ": CreatePipe(stdin) failed");
    SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
  }
  if (pipe_stdout) {
    if (!CreatePipe(&out_rd, &out_wr, &sa, 0)) {
      close_all();
      throw std::runtime_error(name_ + ": CreatePipe(stdout) failed");
    }
    SetHandleInformation(out_rd, HANDLE_FLAG_INHERIT, 0);
  }

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = pipe_stdin ? in_rd : GetStdHandle(STD_INPUT_HANDLE);
  si.hStdOutput = pipe_stdout ? out_wr : GetStdHandle(STD_OUTPUT_HANDLE);
  si.hStdError = (pipe_stdout && merge_stderr) ? out_wr : GetStdHandle(STD_ERROR_HANDLE);

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
  if (in_rd) CloseHandle(in_rd), in_rd = nullptr;
  if (out_wr) CloseHandle(out_wr), out_wr = nullptr;
  if (!ok) {
    const DWORD err = GetLastError();
    close_all();
    throw std::runtime_error(name_ + ": CreateProcessW failed (win32 error " + std::to_string(err) + ")");
  }
  CloseHandle(pi.hThread);
  process_ = pi.hProcess;
  in_ = in_wr;
  out_ = out_rd;
#else
  int in[2] = {-1, -1}, out[2] = {-1, -1};
  auto close_pipes = [&] {
    for (int fd : {in[0], in[1], out[0], out[1]})
      if (fd >= 0) ::close(fd);
  };
  if ((pipe_stdin && !make_cloexec_pipe(in)) || (pipe_stdout && !make_cloexec_pipe(out))) {
    close_pipes();
    throw std::runtime_error(name_ + ": pipe failed");
  }
  std::vector<char*> c_args;
  c_args.reserve(args.size() + 1);
  for (const std::string& a : args) c_args.push_back(const_cast<char*>(a.c_str()));
  c_args.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) {
    close_pipes();
    throw std::runtime_error(name_ + ": posix_spawn_file_actions_init failed");
  }
  if (pipe_stdin) {
    posix_spawn_file_actions_adddup2(&actions, in[0], STDIN_FILENO);
    posix_spawn_file_actions_addclose(&actions, in[0]);
    posix_spawn_file_actions_addclose(&actions, in[1]);
  }
  if (pipe_stdout) {
    posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
    if (merge_stderr) posix_spawn_file_actions_adddup2(&actions, out[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, out[0]);
    posix_spawn_file_actions_addclose(&actions, out[1]);
  }
  pid_t child = -1;
  const int rc = ::posix_spawnp(&child, c_args[0], &actions, nullptr, c_args.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  if (rc != 0) {
    close_pipes();
    throw std::runtime_error(name_ + ": posix_spawnp failed: " + std::string(std::strerror(rc)));
  }
  pid_ = static_cast<std::int64_t>(child);
  if (pipe_stdin) {
    ::close(in[0]);
    in_ = in[1];
    ignore_sigpipe_once();
  }
  if (pipe_stdout) {
    ::close(out[1]);
    out_ = out[0];
  }
#endif
}

Process::~Process() {
#ifdef _WIN32
  if (in_) CloseHandle(static_cast<HANDLE>(in_));
  if (out_) CloseHandle(static_cast<HANDLE>(out_));
  if (process_) {
    WaitForSingleObject(static_cast<HANDLE>(process_), INFINITE);
    CloseHandle(static_cast<HANDLE>(process_));
  }
#else
  if (in_ >= 0) ::close(in_);
  if (out_ >= 0) ::close(out_);
  while (pid_ > 0 && ::waitpid(static_cast<pid_t>(pid_), nullptr, 0) < 0 && errno == EINTR) {}
#endif
}

void Process::write_all(const void* data, std::size_t bytes) const {
  if (bytes == 0) return;
  if (!data) throw std::invalid_argument(name_ + ": null write buffer");
  const auto* p = static_cast<const std::uint8_t*>(data);
#ifdef _WIN32
  if (!in_) throw std::logic_error(name_ + ": stdin pipe is not open");
  for (std::size_t sent = 0; sent < bytes;) {
    const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(bytes - sent, std::size_t(64) << 20));
    DWORD wrote = 0;
    if (!WriteFile(static_cast<HANDLE>(in_), p + sent, chunk, &wrote, nullptr) || wrote == 0)
      throw std::runtime_error(name_ + ": WriteFile failed (win32 error " + std::to_string(GetLastError()) + ")");
    sent += wrote;
  }
#else
  if (in_ < 0) throw std::logic_error(name_ + ": stdin pipe is not open");
  for (std::size_t sent = 0; sent < bytes;) {
    const ssize_t n = ::write(in_, p + sent, bytes - sent);
    if (n > 0) sent += static_cast<std::size_t>(n);
    else if (n < 0 && errno == EINTR) continue;
    else throw std::runtime_error(name_ + " stopped reading its input");
  }
#endif
}

void Process::close_stdin() noexcept {
#ifdef _WIN32
  if (in_) CloseHandle(static_cast<HANDLE>(in_)), in_ = nullptr;
#else
  if (in_ >= 0) ::close(in_), in_ = -1;
#endif
}

std::vector<std::uint8_t> Process::read_all(int timeout_ms) const {
  if (timeout_ms < 0) throw std::invalid_argument(name_ + ": negative read timeout");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  const auto remaining_ms = [&] {
    if (timeout_ms == 0) return -1;
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          deadline - std::chrono::steady_clock::now())
                          .count();
    if (left > 0) return static_cast<int>(left);
#ifdef _WIN32
    if (process_ && !TerminateProcess(static_cast<HANDLE>(process_), 1) &&
        WaitForSingleObject(static_cast<HANDLE>(process_), 0) != WAIT_OBJECT_0)
      throw std::runtime_error(name_ + ": timed out; TerminateProcess failed");
#else
    if (pid_ > 0 && ::kill(static_cast<pid_t>(pid_), SIGKILL) != 0 && errno != ESRCH)
      throw std::runtime_error(name_ + ": timed out; kill failed");
#endif
    throw std::runtime_error(name_ + ": stdout read timed out after " + std::to_string(timeout_ms) + " ms");
  };
  std::vector<std::uint8_t> out;
  std::vector<std::uint8_t> chunk(1 << 16);
#ifdef _WIN32
  if (!out_) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    DWORD available = static_cast<DWORD>(chunk.size());
    if (timeout_ms > 0) {
      const int left_ms = remaining_ms();
      if (!PeekNamedPipe(static_cast<HANDLE>(out_), nullptr, 0, nullptr, &available, nullptr)) {
        if (GetLastError() == ERROR_BROKEN_PIPE) break;
        throw std::runtime_error(name_ + ": PeekNamedPipe failed");
      }
      if (available == 0) {
        const DWORD wait_ms = static_cast<DWORD>(std::min(left_ms, 10));
        if (WaitForSingleObject(static_cast<HANDLE>(process_), wait_ms) == WAIT_OBJECT_0) {
          if (!PeekNamedPipe(static_cast<HANDLE>(out_), nullptr, 0, nullptr, &available, nullptr)) {
            if (GetLastError() == ERROR_BROKEN_PIPE) break;
            throw std::runtime_error(name_ + ": PeekNamedPipe failed");
          }
          if (available == 0) Sleep(wait_ms);
        }
        continue;
      }
    }
    DWORD got = 0;
    const DWORD to_read = std::min<DWORD>(available, static_cast<DWORD>(chunk.size()));
    const BOOL ok = ReadFile(static_cast<HANDLE>(out_), chunk.data(), to_read, &got, nullptr);
    if (got > 0) out.insert(out.end(), chunk.data(), chunk.data() + got);
    if (!ok) {
      const DWORD err = GetLastError();
      if (err == ERROR_BROKEN_PIPE) break;
      throw std::runtime_error("reading " + name_ + " failed (win32 error " + std::to_string(err) + ")");
    }
    if (got == 0) break;
  }
#else
  if (out_ < 0) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    if (timeout_ms > 0) {
      pollfd fd{out_, POLLIN, 0};
      const int rc = ::poll(&fd, 1, remaining_ms());
      if (rc == 0 || (rc < 0 && errno == EINTR)) continue;
      if (rc < 0) throw std::runtime_error(name_ + ": poll failed");
    }
    const ssize_t n = ::read(out_, chunk.data(), chunk.size());
    if (n == 0) break;
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("reading " + name_ + " failed");
    }
    out.insert(out.end(), chunk.data(), chunk.data() + n);
  }
#endif
  return out;
}

int Process::finish(int timeout_ms, const std::atomic<bool>* cancel) {
  if (timeout_ms < 0) throw std::invalid_argument(name_ + ": negative finish timeout");
  close_stdin();
#ifdef _WIN32
  if (!process_) return -1;
  const auto deadline = timeout_ms > 0 ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
                                       : std::chrono::steady_clock::time_point{};
  DWORD wait = WAIT_OBJECT_0;
  bool cancelled = false;
  if (!cancel) {
    wait = WaitForSingleObject(static_cast<HANDLE>(process_),
                               timeout_ms > 0 ? static_cast<DWORD>(timeout_ms) : INFINITE);
  } else {
    for (;;) {
      if (cancel->load(std::memory_order_acquire)) {
        cancelled = true;
        wait = WAIT_TIMEOUT;
        break;
      }
      DWORD slice_ms = 20;
      if (timeout_ms > 0) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                              deadline - std::chrono::steady_clock::now())
                              .count();
        if (left <= 0) {
          wait = WAIT_TIMEOUT;
          break;
        }
        slice_ms = static_cast<DWORD>(std::min<long long>(left, 20));
      }
      wait = WaitForSingleObject(static_cast<HANDLE>(process_), slice_ms);
      if (wait != WAIT_TIMEOUT) break;
    }
  }
  const bool timed_out = !cancelled && wait == WAIT_TIMEOUT;
  bool term_failed = false;
  if (wait != WAIT_OBJECT_0) {
    if (!TerminateProcess(static_cast<HANDLE>(process_), 1) &&
        WaitForSingleObject(static_cast<HANDLE>(process_), 0) != WAIT_OBJECT_0) {
      term_failed = true;
    } else {
      WaitForSingleObject(static_cast<HANDLE>(process_), INFINITE);
    }
  }
  DWORD code = 1;
  if (!term_failed) GetExitCodeProcess(static_cast<HANDLE>(process_), &code);
  CloseHandle(static_cast<HANDLE>(process_));
  process_ = nullptr;
  if (out_) CloseHandle(static_cast<HANDLE>(out_)), out_ = nullptr;
  if (term_failed) throw std::runtime_error(name_ + ": TerminateProcess failed while waiting for exit");
  if (cancelled) return -1;
  if (wait == WAIT_FAILED) throw std::runtime_error(name_ + ": waiting for exit failed");
  if (timed_out) throw std::runtime_error(name_ + ": exit timed out after " + std::to_string(timeout_ms) + " ms");
  return static_cast<int>(code);
#else
  if (pid_ <= 0) return -1;
  int status = 0;
  pid_t rc = -1;
  bool timed_out = false;
  bool cancelled = false;
  const bool poll = timeout_ms > 0 || cancel != nullptr;
  const auto deadline = timeout_ms > 0 ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
                                       : std::chrono::steady_clock::time_point{};
  auto kill_and_reap = [&] {
    if (::kill(static_cast<pid_t>(pid_), SIGKILL) != 0 && errno != ESRCH) {
      pid_ = 0;
      if (out_ >= 0) ::close(out_), out_ = -1;
      throw std::runtime_error(name_ + ": kill failed while waiting for exit");
    }
    do {
      rc = ::waitpid(static_cast<pid_t>(pid_), &status, 0);
    } while (rc < 0 && errno == EINTR);
  };
  for (;;) {
    if (cancel && cancel->load(std::memory_order_acquire)) {
      cancelled = true;
      kill_and_reap();
      break;
    }
    rc = ::waitpid(static_cast<pid_t>(pid_), &status, poll ? WNOHANG : 0);
    if (rc < 0 && errno == EINTR) continue;
    if (rc != 0) break;
    if (timeout_ms > 0 && std::chrono::steady_clock::now() >= deadline) {
      timed_out = true;
      kill_and_reap();
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  pid_ = 0;
  if (out_ >= 0) ::close(out_), out_ = -1;
  if (cancelled) return -1;
  if (timed_out) throw std::runtime_error(name_ + ": exit timed out after " + std::to_string(timeout_ms) + " ms");
  if (rc < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

const char* cuda_driver_library_name() noexcept {
#ifdef _WIN32
  return "nvcuda.dll";
#else
  return "libcuda.so.1";
#endif
}

void* load_nvml_library() noexcept {
#ifdef _WIN32
  if (HMODULE lib = LoadLibraryW(L"nvml.dll")) return static_cast<void*>(lib);
  try {
    const std::wstring pf = win_env_wide(L"ProgramFiles");
    if (!pf.empty()) {
      const std::wstring path = pf + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
      return static_cast<void*>(LoadLibraryW(path.c_str()));
    }
  } catch (...) {}
  return nullptr;
#else
  if (void* lib = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL)) return lib;
  return ::dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
#endif
}

void* load_library(const char* name) noexcept {
  if (!name || !*name) return nullptr;
#ifdef _WIN32
  try {
    return static_cast<void*>(LoadLibraryW(utf8_to_wide(name).c_str()));
  } catch (...) {
    return nullptr;
  }
#else
  return ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#endif
}

void* load_symbol(void* lib, const char* name) noexcept {
  if (!lib || !name || !*name) return nullptr;
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
  return ::dlsym(lib, name);
#endif
}

std::string system_acp_to_utf8(std::string_view raw) noexcept {
#ifdef _WIN32
  if (raw.empty() || raw.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) return {};
  try {
    // Win32 UTF-8 manifest overrides GetACP()/CP_ACP to 65001; query the OS system default ACP directly.
    DWORD acp = 0;
    if (GetLocaleInfoEx(LOCALE_NAME_SYSTEM_DEFAULT, LOCALE_IDEFAULTANSICODEPAGE | LOCALE_RETURN_NUMBER,
                        reinterpret_cast<LPWSTR>(&acp), static_cast<int>(sizeof(acp) / sizeof(wchar_t))) == 0 ||
        acp == 0 || acp == CP_UTF8) {
      return {};
    }
    const UINT cp = static_cast<UINT>(acp);
    const int wn =
        MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, raw.data(), static_cast<int>(raw.size()), nullptr, 0);
    if (wn <= 0) return {};
    std::wstring wide(static_cast<std::size_t>(wn), L'\0');
    if (MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, raw.data(), static_cast<int>(raw.size()), wide.data(), wn) <= 0)
      return {};
    const int un =
        WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), wn, nullptr, 0, nullptr, nullptr);
    if (un <= 0) return {};
    std::string out(static_cast<std::size_t>(un), '\0');
    if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), wn, out.data(), un, nullptr, nullptr) <= 0)
      return {};
    return out;
  } catch (...) {
    return {};
  }
#else
  (void)raw;
  return {};
#endif
}

std::vector<std::string> command_line_args(int argc, char** argv) {
#ifdef _WIN32
  const LPCWSTR cmd = GetCommandLineW();
  if (cmd && *cmd) {
    int wargc = 0;
    struct ArgvGuard {
      LPWSTR* ptr = nullptr;
      ~ArgvGuard() noexcept {
        if (ptr) LocalFree(ptr);
      }
    } guard{CommandLineToArgvW(cmd, &wargc)};
    if (guard.ptr && wargc > 0) {
      std::vector<std::string> out;
      out.reserve(static_cast<std::size_t>(wargc));
      for (int i = 0; i < wargc; ++i) out.push_back(wide_to_utf8(guard.ptr[i]));
      return out;
    }
  }
#endif
  std::vector<std::string> out;
  if (argc > 0 && argv) {
    out.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i] ? argv[i] : "");
  }
  return out;
}

fs::path executable_dir() {
#ifdef _WIN32
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size()) {
      buf.resize(n);
      return fs::path(buf).parent_path();
    }
    buf.resize(buf.size() * 2);
  }
#else
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  return (!ec && !exe.empty()) ? exe.parent_path() : fs::path{};
#endif
}

fs::path home_dir() {
#ifdef _WIN32
  if (const std::wstring p = win_env_wide(L"USERPROFILE"); !p.empty()) return fs::path(p);
  const std::wstring drive = win_env_wide(L"HOMEDRIVE");
  const std::wstring path = win_env_wide(L"HOMEPATH");
  if (!drive.empty() && !path.empty()) return fs::path(drive + path);
  return {};
#else
  const std::string p = env_var("HOME");
  return p.empty() ? fs::path{} : fs::path(p);
#endif
}

std::string env_var(const char* name) {
  if (!name || !*name) return {};
#ifdef _WIN32
  const std::wstring wname = utf8_to_wide(name);
  wchar_t* buf = nullptr;
  std::size_t len = 0;
  if (_wdupenv_s(&buf, &len, wname.c_str()) != 0 || !buf) return {};
  struct FreeGuard {
    wchar_t* ptr = nullptr;
    ~FreeGuard() noexcept { std::free(ptr); }
  } guard{buf};
  return wide_to_utf8(guard.ptr);
#else
  const char* val = std::getenv(name);
  return val ? std::string(val) : std::string{};
#endif
}

void set_env(const char* name, const char* value) {
  if (!name || !*name) return;
#ifdef _WIN32
  const std::wstring wname = utf8_to_wide(name);
  const std::wstring wval = value ? utf8_to_wide(value) : std::wstring{};
  _wputenv_s(wname.c_str(), wval.c_str());
#else
  if (value) ::setenv(name, value, 1);
  else ::unsetenv(name);
#endif
}

void unset_env(const char* name) {
  if (!name || !*name) return;
#ifdef _WIN32
  const std::wstring wname = utf8_to_wide(name);
  _wputenv_s(wname.c_str(), L"");
#else
  ::unsetenv(name);
#endif
}

std::uint64_t process_id() noexcept {
#ifdef _WIN32
  return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

bool is_process_alive(std::uint64_t pid) noexcept {
  if (pid == 0 || pid == process_id()) return true;
#ifdef _WIN32
  if (pid > std::numeric_limits<DWORD>::max()) return false;
  HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
  if (!h) return ::GetLastError() == ERROR_ACCESS_DENIED;
  DWORD code = 0;
  const bool alive = ::GetExitCodeProcess(h, &code) != 0 && code == STILL_ACTIVE;
  ::CloseHandle(h);
  return alive;
#else
  if (pid > static_cast<std::uint64_t>(std::numeric_limits<pid_t>::max())) return false;
  return ::kill(static_cast<pid_t>(pid), 0) == 0 || errno != ESRCH;
#endif
}

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes,
                         const std::atomic<bool>* cancel) {
  if (stdin_bytes > 0 && !stdin_data) throw std::invalid_argument("run_subprocess_stdin: null stdin_data");
  if (cancel && cancel->load(std::memory_order_acquire)) return -1;
  Process proc(args, true, false);
  if (stdin_bytes > 0) proc.write_all(stdin_data, stdin_bytes);
  return proc.finish(0, cancel);
}

}
