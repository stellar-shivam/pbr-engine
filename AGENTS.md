\# C++ / OpenGL ES 3.0 Engine Guardrails (Strict Token \& Speed Rules)



\## 1. File Reading \& Context Discipline

\- NEVER read `build/`, `bin/`, `obj/`, `.git/`, `assets/`, or third-party vendor folders (`glm/`, `glad/`, `stb/`, `imgui/`, etc.).

\- Before exploring `src/`, read `docs/ARCHITECTURE.md` first if it exists.

\- Read ONLY `.h`/`.hpp` headers when checking interfaces. Only read a `.cpp` or `.glsl` file when you are actively modifying it.

\- Do not re-read files already inspected in the current thread unless modified externally.



\## 2. Fast Incremental Verification (No Full Rebuilds)

\- NEVER run full CMake, Ninja, or Gradle builds unless explicitly asked.

\- Verify C++ changes using single-translation-unit syntax checks only:

&#x20; `clang++ -std=c++17 -fsyntax-only -Iinclude -Ivendor <modified\_file.cpp> 2>\&1 | Select-Object -First 25`

\- Verify GLSL ES 3.0 shaders using:

&#x20; `glslangValidator <modified\_shader.vert|frag> 2>\&1 | Select-Object -First 25`

\- Always cap terminal output to the first 25 lines (`Select-Object -First 25` on Windows/PowerShell or `head -n 25` on bash). Never dump cascading template/linker logs.



\## 3. Minimal Edits \& Execution Speed

\- Plan briefly in 3–5 bullet points max before editing; do not write multi-paragraph essays.

\- Output minimal diffs—only modify target functions or blocks. Never rewrite an entire file when a targeted patch works.

\- Fix the first root compiler/shader error only, then re-verify. Do not guess across multiple cascading errors.

\- Target OpenGL ES 3.0 (`#version 300 es`) constraints: favor `mediump` where safe, minimize draw calls/texture taps, and avoid desktop-only GL extensions.

