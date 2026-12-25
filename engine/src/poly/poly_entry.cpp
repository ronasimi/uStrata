// src/poly/poly_entry.cpp - standalone strata-poly entry point (the unified strata binary links strata_poly_lib directly).
namespace strata::poly {
int poly_main(int argc, char** argv);
}

int main(int argc, char** argv) {
    return strata::poly::poly_main(argc, argv);
}
