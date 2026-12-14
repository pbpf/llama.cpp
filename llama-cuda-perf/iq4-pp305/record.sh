#!/bin/bash
set -euo pipefail
systemctl --user show llama-vision.service -p MainPID -p NRestarts -p ActiveState -p ExecMainStartTimestamp
sha256sum /opt/llama/model.ini ~/.config/systemd/user/llama-vision.service{,.d/*} /opt/llama/bin/llama-server /opt/llama/lib/*.so
stat -c '%n %i %s %Y' /opt/llama/lib/llama.cpp/models/*IQ4_XS-*.gguf
