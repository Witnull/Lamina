// src/qwen35/q36_main.cpp - lamina-q36: the engine path of Qwen3.6 and Qwen3.8-27B on its own (the same entry point
// `lamina-engine` switches to for a qwen35moe or qwen35 model).
#include "lamina/qwen35/engine.hpp"

int main(int argc, char** argv) { return lamina::qwen35::run(argc, argv); }
