using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace Predicta.Logging
{
    /// <summary>
    /// Log severity levels
    /// </summary>
    public enum LogLevel
    {
        Trace = 0,      // Detailed trace information
        Debug = 1,      // Debug information
        Info = 2,       // Informational messages
        Warning = 3,    // Warning messages
        Error = 4,      // Error messages
        None = 5        // No logging
    }

    /// <summary>
    /// Represents a single log entry
    /// </summary>
    public class LogEntry
    {
        public DateTime Timestamp { get; set; }
        public LogLevel Level { get; set; }
        public string Source { get; set; }
        public string Message { get; set; }
        public Exception Exception { get; set; }
        public int ThreadId { get; set; }
        public int ProcessId { get; set; }

        public override string ToString()
        {
            string levelStr = Level.ToString().ToUpper().PadRight(7);
            string sourceStr = Source.Length > 15 ? Source.Substring(0, 15) : Source.PadRight(15);
            string msg = $"[{Timestamp:HH:mm:ss.fff}] {levelStr} tid={ThreadId,-6} pid={ProcessId,-6} [{sourceStr}] {Message}";
            
            if (Exception != null)
            {
                msg += $"\n  Exception: {Exception.GetType().Name}: {Exception.Message}";
                if (Exception.StackTrace != null)
                {
                    var firstLine = Exception.StackTrace.Split('\n')[0].Trim();
                    msg += $"\n  Stack: {firstLine}";
                }
            }
            
            return msg;
        }
    }

    /// <summary>
    /// Centralized logging manager with configurable levels and file output
    /// Thread-safe singleton implementation
    /// </summary>
    public class LogManager
    {
        private static readonly Lazy<LogManager> _instance = 
            new Lazy<LogManager>(() => new LogManager());
        
        public static LogManager Instance => _instance.Value;

        private readonly object _lock = new object();
        private readonly Queue<LogEntry> _buffer;
        private readonly int _maxBufferSize = 1000;
        private LogLevel _minLevel = LogLevel.Info;
        private string _logFilePath = null;
        private bool _enableFileLogging = false;

        private LogManager()
        {
            _buffer = new Queue<LogEntry>();
            LoadConfiguration();
        }

        /// <summary>
        /// Load configuration from file or use defaults
        /// </summary>
        private void LoadConfiguration()
        {
            try
            {
                string configDir = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                    "Predicta"
                );
                
                string configPath = Path.Combine(configDir, "config.txt");

                if (File.Exists(configPath))
                {
                    var lines = File.ReadAllLines(configPath);
                    foreach (var line in lines)
                    {
                        if (string.IsNullOrWhiteSpace(line) || line.TrimStart().StartsWith("#"))
                            continue;

                        if (line.StartsWith("LOG_LEVEL="))
                        {
                            var levelStr = line.Substring("LOG_LEVEL=".Length).Trim();
                            if (Enum.TryParse<LogLevel>(levelStr, true, out var level))
                            {
                                _minLevel = level;
                            }
                        }
                        else if (line.StartsWith("LOG_FILE="))
                        {
                            _logFilePath = line.Substring("LOG_FILE=".Length).Trim();
                            _enableFileLogging = !string.IsNullOrEmpty(_logFilePath);
                        }
                    }
                }
                else
                {
                    // Default: Info level for production, Debug for development
#if DEBUG
                    _minLevel = LogLevel.Debug;
#else
                    _minLevel = LogLevel.Info;
#endif
                }
            }
            catch
            {
                // Fail silently, use defaults
#if DEBUG
                _minLevel = LogLevel.Debug;
#else
                _minLevel = LogLevel.Info;
#endif
            }
        }

        /// <summary>
        /// Set minimum log level at runtime
        /// </summary>
        public void SetMinLevel(LogLevel level)
        {
            lock (_lock)
            {
                _minLevel = level;
            }
        }

        /// <summary>
        /// Enable or disable file logging
        /// </summary>
        public void SetFileLogging(bool enable, string filePath = null)
        {
            lock (_lock)
            {
                _enableFileLogging = enable;
                if (!string.IsNullOrEmpty(filePath))
                {
                    _logFilePath = filePath;
                }
            }
        }

        /// <summary>
        /// Log a message with specified level
        /// </summary>
        public void Log(LogLevel level, string source, string message, Exception ex = null)
        {
            // Early exit if below minimum level - zero overhead
            if (level < _minLevel) return;

            lock (_lock)
            {
                var entry = new LogEntry
                {
                    Timestamp = DateTime.Now,
                    Level = level,
                    Source = source,
                    Message = message,
                    Exception = ex,
                    ThreadId = Thread.CurrentThread.ManagedThreadId,
                    ProcessId = Process.GetCurrentProcess().Id
                };

                // Add to circular buffer
                _buffer.Enqueue(entry);
                if (_buffer.Count > _maxBufferSize)
                {
                    _buffer.Dequeue();
                }

                // Write to file if enabled
                if (_enableFileLogging && !string.IsNullOrEmpty(_logFilePath))
                {
                    try
                    {
                        string logDir = Path.GetDirectoryName(_logFilePath);
                        if (!string.IsNullOrEmpty(logDir) && !Directory.Exists(logDir))
                        {
                            Directory.CreateDirectory(logDir);
                        }
                        
                        File.AppendAllText(_logFilePath, entry.ToString() + "\n");
                    }
                    catch
                    {
                        // Fail silently - don't break plugin if logging fails
                    }
                }
            }
        }

        // Convenience methods
        public void Trace(string source, string message) => Log(LogLevel.Trace, source, message);
        public void Debug(string source, string message) => Log(LogLevel.Debug, source, message);
        public void Info(string source, string message) => Log(LogLevel.Info, source, message);
        public void Warning(string source, string message) => Log(LogLevel.Warning, source, message);
        public void Error(string source, string message, Exception ex = null) => Log(LogLevel.Error, source, message, ex);

        /// <summary>
        /// Get recent log entries as formatted strings
        /// </summary>
        public List<string> GetRecentLogs(int count = 1000)
        {
            lock (_lock)
            {
                var entries = _buffer.ToList();
                int startIndex = Math.Max(0, entries.Count - count);
                int takeCount = Math.Min(count, entries.Count);
                
                return entries
                    .Skip(startIndex)
                    .Take(takeCount)
                    .Select(e => e.ToString())
                    .ToList();
            }
        }

        /// <summary>
        /// Clear log buffer
        /// </summary>
        public void Clear()
        {
            lock (_lock)
            {
                _buffer.Clear();
            }
        }

        /// <summary>
        /// Get current minimum log level
        /// </summary>
        public LogLevel GetCurrentLevel()
        {
            lock (_lock)
            {
                return _minLevel;
            }
        }

        /// <summary>
        /// Check if a log level is enabled
        /// </summary>
        public bool IsEnabled(LogLevel level)
        {
            return level >= _minLevel;
        }

        /// <summary>
        /// Get the effective log file path (as configured by LOG_FILE in config.txt).
        /// Returns null when file logging is not configured.
        /// </summary>
        public string GetLogFilePath()
        {
            lock (_lock)
            {
                return _enableFileLogging ? _logFilePath : null;
            }
        }

        /// <summary>
        /// Short, stable digest used to tag inputs/outputs in trace messages.
        /// </summary>
        public static string ShortHash(string value)
        {
            if (string.IsNullOrEmpty(value)) return "0000000000000000";
            using (var sha = SHA1.Create())
            {
                byte[] hash = sha.ComputeHash(Encoding.UTF8.GetBytes(value));
                var sb = new StringBuilder(16);
                for (int i = 0; i < 8; i++) sb.Append(hash[i].ToString("x2"));
                return sb.ToString();
            }
        }
    }
}

