#!/bin/sh
# Run in an independent extracted source tree when rebuilding for another CPU.
set -eu
cd "$(dirname "$0")"
compiler=${CXX:-c++}
"$compiler" -std=c++17 -O3 -DNDEBUG pricing_src/core.cpp -o pricing_src/pricing_core
"$compiler" -std=c++17 -O3 -DNDEBUG pricing_shape_native.cpp -o pricing_shape_bin
"$compiler" -std=c++17 -O3 -DNDEBUG pricing_envelope_native.cpp -o pricing_envelope_bin
"$compiler" -std=c++17 -O3 -shared -fPIC resource_grid.cpp -o resource_grid_kernel.so
"$compiler" -std=c++17 -O3 -shared -fPIC pack_balance_native.cpp -o pack_balance_native.so
"$compiler" -std=c++17 -O3 -shared -fPIC primal_src/search.cpp -o primal_src/search.so
"$compiler" -std=c++17 -O3 -shared -fPIC contact_src/core.cpp -o contact_src/contact_core.so
"$compiler" -std=c++17 -O3 -shared -fPIC contact_src/pivot_catalog.cpp -o contact_src/pivot_catalog.so
"$compiler" -std=c++17 -O3 -Wall -Wextra -Werror audit_src/timed_core.cpp -o audit_src/timed_core
"$compiler" -std=c++17 -O3 -Wall -Wextra -Werror audit_src/timed_flow.cpp -o audit_src/timed_flow
