#!/bin/bash
# After the project ends (final report is due Tue 15 Dec 2026): put both machines back as they were.
# Do NOT run this while anything in this folder still needs the laptop: the last step removes our access to it.
#     bash leftover/90_undo_system_changes.sh
# Every step asks first. Nothing here touches outputs/, data/ or the repo. These steps have not been run before:
# if one fails, the command it tried is printed so the laptop's owner can run it by hand.
source "$(dirname "$0")/lib.sh"
win() { echo "  running on the laptop (Windows): $1"; $SSH_BASE "$LAPTOP" "$1" 2>&1 | tr -d '\000\r' | sed 's/^/    /'; }
echo "Mac, already done on 3 Dec: sleep re-enabled (pmset disablesleep 0)."
echo
echo "1. Laptop memory limits. We created C:\\Users\\ASUS\\.wslconfig (memory=12GB, swap=16GB, swap file on D:)."
if ask "   Delete that file and D:\\wsl-swap.vhdx, then restart Ubuntu (wsl --shutdown)?"; then
  laptop_connect
  win 'wsl --shutdown'
  win 'Remove-Item -Force C:\Users\ASUS\.wslconfig'
  win 'Remove-Item -Force D:\wsl-swap.vhdx'
fi
echo
echo "2. Tailscale on the laptop was set to keep running when nobody is logged in (tailscale set --unattended=true)."
if ask "   Switch that off?"; then laptop_connect; win 'tailscale set --unattended=false'; fi
echo
echo "3. If you installed the CUDA compiler with 10_gptq_awq.sh: in the laptop's Ubuntu run  sudo apt-get remove -y nvidia-cuda-toolkit && sudo apt-get autoremove -y"
echo "   The separate Python environment for GPTQ/AWQ is the folder ~/venv_gptq in Ubuntu; delete it if nobody needs it."
echo
echo "4. SSH access to the laptop. This is the LAST step: after it this Mac can no longer reach the laptop."
if ask "   Remove our key from the laptop (C:\\ProgramData\\ssh\\administrators_authorized_keys)?"; then
  laptop_connect
  win 'Remove-Item -Force C:\ProgramData\ssh\administrators_authorized_keys'
  laptop_disconnect
  echo "   On this Mac you can now delete by hand: ~/.ssh/fta_winlaptop and ~/.ssh/fta_winlaptop.pub, ~/.local/bin/fta-wssh,"
  echo "   ~/.local/bin/fta-wsl-run, and the 'Match host 10.0.0.253' block (3 lines) in ~/.ssh/config."
fi
echo
echo "5. The laptop still has the repo and about 40 GB of models and outputs under /home/tanush/. Its owner decides whether to keep them."
