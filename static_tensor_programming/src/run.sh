#!/bin/bash

set -euo pipefail

# 在这里更改版本
version="add_custom"
# version="add_custom_v1"
# version="add_custom_v2"
# version="add_custom_v3"
# version="add_custom_v4"
# version="add_custom_v5"

script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$script_dir/$version"
bash build.sh
cd build_out
./custom_opp_ubuntu_aarch64.run --install-path="${HOME}"

cd ..
g++ -I"$ASCEND_TOOLKIT_HOME/include" -I"${HOME}/vendors/customize/op_api/include" -L"$ASCEND_TOOLKIT_HOME/lib64" -L"${HOME}/vendors/customize/op_api/lib" "$script_dir/test.cpp" -lcust_opapi -lnnopbase -lacl_rt -o "$script_dir/${version}/${version}_op"

"$script_dir/${version}/${version}_op"

# 性能分析
# mkdir -p "$script_dir/prof"
# msprof op --output="$script_dir/prof" "$script_dir/${version}/${version}_op"