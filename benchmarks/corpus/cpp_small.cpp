#include <iostream>
#include <vector>
#include <string>
#include <map>

namespace sada {

class Analisador {
public:
    Analisador(int rigor = 1) : rigor_(rigor) {}

    int analisar(const std::vector<int>& dados) {
        int total = 0;
        for (int x : dados) {
            total += x;
        }
        return total * rigor_;
    }

    void imprimir(const std::string& msg) {
        std::cout << msg << std::endl;
    }

private:
    int rigor_;
};

struct No {
    std::string id;
    double peso;
    std::vector<No*> vizinhos;
};

void processar(No* no) {
    if (!no) return;
    for (auto* v : no->vizinhos) {
        processar(v);
    }
}

double calcular_peso(const std::map<std::string, double>& m) {
    double s = 0.0;
    for (const auto& [k, v] : m) {
        s += v;
    }
    return s;
}

} // namespace sada

int main() {
    sada::Analisador a(2);
    std::vector<int> dados = {1, 2, 3, 4};
    int r = a.analisar(dados);
    a.imprimir("resultado: " + std::to_string(r));
    return 0;
}
