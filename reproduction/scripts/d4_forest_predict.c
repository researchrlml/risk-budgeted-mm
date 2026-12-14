#include <math.h>
#include <stdint.h>

void predict_d4_forest(
    double *output, const double *input, int rows, int columns, double baseline,
    const int32_t *roots, int tree_count, const int32_t *left, const int32_t *right,
    const int32_t *feature, const double *threshold, const double *value,
    const uint8_t *missing_left
) {
    for (int row = 0; row < rows; ++row) {
        double prediction = baseline;
        const double *features = input + row * columns;
        for (int tree = 0; tree < tree_count; ++tree) {
            int32_t node = roots[tree];
            while (left[node] >= 0) {
                double observation = features[feature[node]];
                int take_left = isnan(observation) ? missing_left[node] : observation <= threshold[node];
                node = take_left ? left[node] : right[node];
            }
            prediction += value[node];
        }
        output[row] = prediction;
    }
}
