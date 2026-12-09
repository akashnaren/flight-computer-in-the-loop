// Causal trailing quantiles.
//
// At index t the window is values[max(0, t - window + 1) : t + 1].
// Quartiles use the same linear interpolation as numpy.quantile's
// default method: index q * (m - 1) between the two neighbouring
// order statistics. An order-statistic tree keeps the window sorted.
// Equal values stay distinguishable because the key is (value, index).

#include <cmath>
#include <utility>

#include <ext/pb_ds/assoc_container.hpp>
#include <ext/pb_ds/tree_policy.hpp>

using std::pair;

typedef __gnu_pbds::tree<
    pair<double, int>,
    __gnu_pbds::null_type,
    std::less<pair<double, int>>,
    __gnu_pbds::rb_tree_tag,
    __gnu_pbds::tree_order_statistics_node_update>
    OrderTree;

static double interpolated(const OrderTree &tree, double q) {
    const int m = static_cast<int>(tree.size());
    const double idx = q * static_cast<double>(m - 1);
    const int lo = static_cast<int>(std::floor(idx));
    const int hi = static_cast<int>(std::ceil(idx));
    const double left = tree.find_by_order(lo)->first;
    const double right = tree.find_by_order(hi)->first;
    return left + (idx - static_cast<double>(lo)) * (right - left);
}

extern "C" void rolling_quantile(
    const double *values,
    int n,
    int window,
    double q_low,
    double q_high,
    double *low_out,
    double *high_out) {
    OrderTree tree;
    for (int t = 0; t < n; ++t) {
        tree.insert(pair<double, int>(values[t], t));
        if (t >= window) {
            tree.erase(pair<double, int>(values[t - window], t - window));
        }
        low_out[t] = interpolated(tree, q_low);
        high_out[t] = interpolated(tree, q_high);
    }
}
