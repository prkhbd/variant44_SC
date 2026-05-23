#include <iostream>
#include <vector>
#include <array>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <chrono>

using namespace std;

const int N = 17;
const int SIZE = 1 << N;
const int HALF = 1 << (N - 1);
const int IDEAL_AVG = N * HALF;

const uint32_t FIELD_MASK = SIZE - 1;
const uint64_t MOD_POLY = (1ULL << 17) | (1ULL << 3) | 1ULL;

struct CoordinateStats {
    int disbalance = 0;
    int algebraicDegree = 0;
    int nonlinearity = 0;
    int correlationImmunity = 0;

    array<int, N> avalanche{};
    array<double, N> avalancheDev{};
};

struct FunctionStats {
    string name;
    int exponent = 0;

    int algebraicDegree = 0;

    array<int, N> averageAvalanche{};
    array<double, N> averageDev{};

    bool hasStrictAvalanche = true;
    bool hasAverageAvalanche = true;

    double mdp = 0.0;
    int mdpCount = 0;

    vector<CoordinateStats> coord;
    double timeSeconds = 0.0;
};

int hammingWeight(int value) {
    return __builtin_popcount((unsigned)value);
}

uint32_t multiplyInField(uint32_t a, uint32_t b) {
    uint64_t product = 0;

    for (int i = 0; i < N; i++) {
        if ((b >> i) & 1U) {
            product ^= (uint64_t)a << i;
        }
    }

    for (int degree = 2 * N - 2; degree >= N; degree--) {
        if ((product >> degree) & 1ULL) {
            product ^= MOD_POLY << (degree - N);
        }
    }

    return (uint32_t)(product & FIELD_MASK);
}

uint32_t powerInField(uint32_t base, int exponent) {
    uint32_t result = 1;

    while (exponent > 0) {
        if (exponent & 1) {
            result = multiplyInField(result, base);
        }

        base = multiplyInField(base, base);
        exponent >>= 1;
    }

    return result;
}

void fastWalshTransform(vector<int>& values) {
    for (int block = 1; block < SIZE; block <<= 1) {
        for (int start = 0; start < SIZE; start += 2 * block) {
            for (int j = 0; j < block; j++) {
                int left = values[start + j];
                int right = values[start + j + block];

                values[start + j] = left + right;
                values[start + j + block] = left - right;
            }
        }
    }
}

void fastMobiusTransform(vector<int>& values) {
    for (int bit = 0; bit < N; bit++) {
        for (int mask = 0; mask < SIZE; mask++) {
            if (mask & (1 << bit)) {
                values[mask] ^= values[mask ^ (1 << bit)];
            }
        }
    }
}

vector<uint32_t> buildFunctionTable(int exponent) {
    vector<uint32_t> table(SIZE);

    for (int x = 0; x < SIZE; x++) {
        table[x] = powerInField((uint32_t)x, exponent);
    }

    return table;
}

CoordinateStats analyzeCoordinate(const vector<uint32_t>& table, int coordinate) {
    CoordinateStats stats;
    vector<int> truth(SIZE);

    for (int x = 0; x < SIZE; x++) {
        truth[x] = (table[x] >> coordinate) & 1U;
    }

    vector<int> walsh(SIZE);

    for (int x = 0; x < SIZE; x++) {
        walsh[x] = truth[x] ? -1 : 1;
    }

    fastWalshTransform(walsh);

    stats.disbalance = walsh[0];

    int maxAbsWalsh = 0;
    int minNonZeroWeight = N + 1;

    for (int a = 0; a < SIZE; a++) {
        maxAbsWalsh = max(maxAbsWalsh, abs(walsh[a]));

        if (a != 0 && walsh[a] != 0) {
            minNonZeroWeight = min(minNonZeroWeight, hammingWeight(a));
        }
    }

    stats.nonlinearity = HALF - maxAbsWalsh / 2;

    stats.correlationImmunity = minNonZeroWeight - 1;

    if (stats.correlationImmunity > N) {
        stats.correlationImmunity = N;
    }

    vector<int> anf = truth;
    fastMobiusTransform(anf);

    for (int mask = 0; mask < SIZE; mask++) {
        if (anf[mask]) {
            stats.algebraicDegree =
                max(stats.algebraicDegree, hammingWeight(mask));
        }
    }

    for (int variable = 0; variable < N; variable++) {
        int flip = 1 << variable;
        int changed = 0;

        for (int x = 0; x < SIZE; x++) {
            changed += truth[x] ^ truth[x ^ flip];
        }

        stats.avalanche[variable] = changed;
        stats.avalancheDev[variable] =
            fabs(changed - HALF) * 100.0 / HALF;
    }

    return stats;
}

double computeMDP(const vector<uint32_t>& table, int& maxCount) {
    vector<int> count(SIZE, 0);

    for (int x = 0; x < SIZE; x++) {
        uint32_t diff = table[x] ^ table[x ^ 1];
        count[diff]++;
    }

    maxCount = *max_element(count.begin(), count.end());

    return (double)maxCount / SIZE;
}

FunctionStats analyzeFunction(const string& name, int exponent) {
    auto start = chrono::high_resolution_clock::now();

    FunctionStats stats;
    stats.name = name;
    stats.exponent = exponent;
    stats.coord.resize(N);

    vector<uint32_t> table = buildFunctionTable(exponent);

    for (int coordinate = 0; coordinate < N; coordinate++) {
        stats.coord[coordinate] = analyzeCoordinate(table, coordinate);

        stats.algebraicDegree =
            max(stats.algebraicDegree,
                stats.coord[coordinate].algebraicDegree);
    }

    for (int variable = 0; variable < N; variable++) {
        int flip = 1 << variable;
        int changedBits = 0;

        for (int x = 0; x < SIZE; x++) {
            changedBits += hammingWeight(table[x] ^ table[x ^ flip]);
        }

        stats.averageAvalanche[variable] = changedBits;
        stats.averageDev[variable] =
            fabs(changedBits - IDEAL_AVG) * 100.0 / IDEAL_AVG;

        if (changedBits != IDEAL_AVG) {
            stats.hasAverageAvalanche = false;
        }
    }

    for (int coordinate = 0; coordinate < N; coordinate++) {
        for (int variable = 0; variable < N; variable++) {
            if (stats.coord[coordinate].avalanche[variable] != HALF) {
                stats.hasStrictAvalanche = false;
            }
        }
    }

    stats.mdp = computeMDP(table, stats.mdpCount);

    auto finish = chrono::high_resolution_clock::now();
    stats.timeSeconds = chrono::duration<double>(finish - start).count();

    return stats;
}

void printSeparator(char symbol = '-') {
    for (int i = 0; i < 110; i++) {
        cout << symbol;
    }
    cout << "\n";
}

void printPartAHeader() {
    cout << "\n";
    printSeparator('=');
    cout << "Пункт а). Для кожної координатної функції визначаються:\n";
    cout << "а1. Дисбаланс\n";
    cout << "а2. Алгебраїчний степінь\n";
    cout << "а3. Нелінійність\n";
    cout << "а4. Рівень кореляційного імунітету\n";
    cout << "а5. Коефіцієнти розповсюдження помилок по кожній змінній\n";
    cout << "а6. Відносне відхилення коефіцієнтів розповсюдження помилок у процентах\n";
}

void printPartBHeader() {
    cout << "\n";
    printSeparator('=');
    cout << "Пункт б). Для булевої функції в цілому визначаються:\n";
    cout << "б1. Алгебраїчний степінь\n";
    cout << "б2. Коефіцієнти розповсюдження помилок у середньому по кожній змінній\n";
    cout << "б3. Відносне відхилення цих коефіцієнтів у процентах\n";
    cout << "б4. Наявність лавинного ефекту нульового рівня\n";
    cout << "б5. Наявність строгого лавинного ефекту в середньому\n";
    cout << "б6. Максимум диференціальної імовірності\n";
}

void printPartAResults(const FunctionStats& stats) {
    cout << "\n";
    printSeparator('=');
    cout << "Результати пункту а) для функції "
         << stats.name << "(x) = x^" << stats.exponent << "\n";
    cout << "GF(2^17), p(x) = x^17 + x^3 + 1\n";
    printSeparator('=');

    cout << "\nа1-а4\n";

    cout << setw(8)  << "Коорд."
         << setw(14) << "а1 Дисб."
         << setw(14) << "а2 Степ."
         << setw(16) << "а3 Нелін."
         << setw(18) << "а4 Кор.ім."
         << "\n";

    printSeparator();

    for (int coordinate = 0; coordinate < N; coordinate++) {
        const CoordinateStats& c = stats.coord[coordinate];

        cout << setw(8)  << ("y" + to_string(coordinate + 1))
             << setw(14) << c.disbalance
             << setw(14) << c.algebraicDegree
             << setw(16) << c.nonlinearity
             << setw(18) << c.correlationImmunity
             << "\n";
    }

    cout << "\nа5-а6\n";

    for (int coordinate = 0; coordinate < N; coordinate++) {
        const CoordinateStats& c = stats.coord[coordinate];

        cout << "\nКоординатна функція y" << coordinate + 1 << "\n";

        cout << setw(8)  << "Змінна"
             << setw(14) << "а5 K_i"
             << setw(20) << "а6 Відх., %"
             << "\n";

        printSeparator();

        for (int variable = 0; variable < N; variable++) {
            cout << setw(8)  << ("x" + to_string(variable + 1))
                 << setw(14) << c.avalanche[variable]
                 << setw(20) << fixed << setprecision(2)
                 << c.avalancheDev[variable]
                 << "\n";
        }
    }
}

void printPartBResults(const FunctionStats& stats) {
    cout << "\n";
    printSeparator('=');
    cout << "Результати пункту б) для функції "
         << stats.name << "(x) = x^" << stats.exponent << "\n";
    cout << "GF(2^17), p(x) = x^17 + x^3 + 1\n";
    printSeparator('=');

    cout << "б1. Алгебраїчний степінь: "
         << stats.algebraicDegree << "\n";

    cout << "б4. Наявність лавинного ефекту нульового рівня: "
         << (stats.hasStrictAvalanche ? "так" : "ні") << "\n";

    cout << "б5. Наявність строгого лавинного ефекту в середньому: "
         << (stats.hasAverageAvalanche ? "так" : "ні") << "\n";

    cout << "б6. Максимум диференціальної імовірності: "
         << fixed << setprecision(8)
         << stats.mdp
         << " = " << stats.mdpCount
         << " / " << SIZE << "\n";

    cout << "Час обчислення: "
         << fixed << setprecision(3)
         << stats.timeSeconds << " с\n";

    cout << "\nб2-б3\n";

    cout << setw(8)  << "Змінна"
         << setw(18) << "б2 K_i(F)"
         << setw(20) << "б3 Відх., %"
         << "\n";

    printSeparator();

    for (int variable = 0; variable < N; variable++) {
        cout << setw(8)  << ("x" + to_string(variable + 1))
             << setw(18) << stats.averageAvalanche[variable]
             << setw(20) << fixed << setprecision(2)
             << stats.averageDev[variable]
             << "\n";
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cout << "Завдання підвищеної складності, варіант 7\n";
    cout << "n = 17, N = 271, M = 270\n";
    cout << "GF(2^17), p(x) = x^17 + x^3 + 1\n";
    cout << "x1/y1 відповідають молодшому біту.\n";

    FunctionStats fStats = analyzeFunction("f", 271);
    FunctionStats gStats = analyzeFunction("g", 270);

    printPartAHeader();
    printPartAResults(fStats);
    printPartAResults(gStats);

    printPartBHeader();
    printPartBResults(fStats);
    printPartBResults(gStats);

    return 0;
}