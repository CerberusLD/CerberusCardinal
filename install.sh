#!/usr/bin/env bash
# Compila Cardinal para esta CPU y lo instala en ~/.local/bin/cardinal.
set -euo pipefail
cd "$(dirname "$0")"
command -v cargo >/dev/null || export PATH="$HOME/.cargo/bin:$PATH"
cargo install --path . --bin cardinal --root "$HOME/.local" --force --locked
case ":$PATH:" in
  *":$HOME/.local/bin:"*) ;;
  *) echo "Añade ~/.local/bin a tu PATH:  echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc" ;;
esac
echo "Instalado: $(command -v cardinal || echo "$HOME/.local/bin/cardinal")"
