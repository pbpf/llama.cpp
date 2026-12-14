#include "doctor.hpp"
#include <iostream>
int main() {
  namespace cli=basalt::program::cli;
  const auto report=cli::machine_report();
  std::cout << cli::machine_json(report) << std::endl;
  for (auto &s:report.findings) if(s.problem) return 1;
}
