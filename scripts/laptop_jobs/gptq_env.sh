# Sourced by the GPTQ/AWQ jobs. If the CUDA compiler was installed into ~/venv_gptq from PyPI (nvidia-cuda-nvcc),
# point CUDA_HOME at it so gptqmodel can build its kernels. Nothing is installed system-wide.
V=~/venv_gptq
NVCC="$(find $V/lib -name nvcc -type f 2>/dev/null | head -1)"
if [ -n "$NVCC" ]; then
  export CUDA_HOME="$(dirname "$(dirname "$NVCC")")"
  export PATH="$CUDA_HOME/bin:$V/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
  # the pip wheels ship libcudart.so.13 etc. without the unversioned names a linker looks for
  for f in "$CUDA_HOME"/lib/lib*.so.[0-9]*; do b="${f%%.so.*}.so"; [ -e "$b" ] || ln -s "$(basename "$f")" "$b"; done
  [ -e "$CUDA_HOME/lib64" ] || ln -s lib "$CUDA_HOME/lib64"
  echo "CUDA_HOME=$CUDA_HOME ($("$NVCC" --version | tail -1))"
else
  echo "no nvcc in $V"
fi
