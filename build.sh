#!/bin/sh
set -eu
cd "$(dirname "$0")"
compiler=${CXX:-c++}
"$compiler" -std=c++17 -O3 price.cpp -o price
"$compiler" -std=c++17 -O3 audit_price.cpp -o audit_price
"$compiler" -std=c++17 -O3 -DNDEBUG strongroot/pricing_src/core.cpp -o strongroot/pricing_src/pricing_core
"$compiler" -std=c++17 -O3 -shared -fPIC strongroot/resource_grid.cpp -o strongroot/resource_grid_kernel.so
"$compiler" -std=c++17 -O3 -shared -fPIC -DNDEBUG strongroot/contact_src/core.cpp -o strongroot/contact_src/contact_core.so
"$compiler" -std=c++17 -O3 -shared -fPIC primal_src/search.cpp -o primal_src/search.so
"$compiler" -std=c++17 -O3 -Wall -Wextra -Werror audit_src/timed_core.cpp -o audit_src/timed_core
"$compiler" -std=c++17 -O3 -Wall -Wextra -Werror audit_src/timed_flow.cpp -o audit_src/timed_flow
