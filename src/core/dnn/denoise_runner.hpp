#pragma once
#include <cstdlib>
#include <iostream>
#include <cstdio>
#include <memory>
#include <string>
#include <array>

inline std::string execAndCapture(const std::string &cmd) {
    std::array<char, 256> buffer{};
    std::string result;

    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "ERROR";

    while (fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
        result += buffer.data();
    }

    pclose(pipe);
    return result;
}

inline std::string runDnCNN(const std::string &inputPath) {
    std::string projectRoot =
        "/Users/andresmorocho/Downloads/Vision_por_Computador/PROYECTO";

    std::string script =
        projectRoot + "/python/denoise.py";

    std::string cmd =
        "cd " + projectRoot + " && "
        "/bin/zsh -i -c "
        "\"source venv-denoise/bin/activate && python '" + script + "' '" + inputPath + "'\"";

    std::string output = execAndCapture(cmd);

    return output;
}
