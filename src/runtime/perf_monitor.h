#pragma once

#include <functional>
#include <string>

class PS2Runtime;

namespace dq8::perf
{
// Benchmark instrumentation for slow devices. Everything is off unless asked for:
//
//   DQ8_PERF_LOG=<file>    every DQ8_PERF_INTERVAL seconds (default 5) one line
//                          with guest speed (vsyncs and displayed frames per
//                          second), CPU use per thread, clock, temperature and
//                          memory; a summary at the end
//   DQ8_PROFILE=<file>     sample where the CPU time goes, DQ8_PROFILE_HZ times
//                          per CPU second (default 1000; the kernel tick caps
//                          it). Turn it into a report with
//                          tools/perf/symbolize_profile.py
//   DQ8_MEASURE_FROM_VSYNC=<n>  profile, and report the speed, only from this
//                          guest vsync on (skips boot and logos)
//   DQ8_PERF_STAGES=<name>=<first>-<last>,...  also report these stretches of
//                          guest vsyncs on their own (the opening movie, the
//                          title...), with the longest time a picture stayed
//   DQ8_EXIT_AT_VSYNC=<n>  write the reports and quit when the guest reaches
//                          this vsync: every device measures the same stretch
//                          (either number as "+50" counts from the state the
//                          game was loaded from)
//   DQ8_EXIT_AFTER=<secs>  write the reports and quit after this long anyway
//
// Linux only; on other systems these variables are ignored.
void start(PS2Runtime &runtime);

// A line of its own in every report, for what this file knows nothing about.
// `report` gets the seconds since the last one. Set it before start().
void setExtraReport(std::function<std::string(double seconds)> report);

// Called before DQ8_EXIT_AT_VSYNC or DQ8_EXIT_AFTER end the process, which
// closes nothing. Set it before start().
void setBeforeExit(std::function<void()> settle);

// Stops sampling and writes the reports. Safe to call more than once.
void finish();
} // namespace dq8::perf
