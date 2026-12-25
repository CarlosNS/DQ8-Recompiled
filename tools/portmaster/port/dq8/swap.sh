# Sourced by the launchers. A console with 1 GB keeps its own menu in memory
# while the game runs: with somewhere to put it aside, the game gets the room.
# Only where the player made such a file: swap.conf beside this one says
# SWAP_FILE=/a/file, prepared with mkswap, on ext4 or FAT (never on a FUSE
# mount, as Knulli's exFAT is, where it can lock the console up).
swap_on() {
  SWAP_FILE=""
  [ -f "$GAMEDIR/swap.conf" ] && . "$GAMEDIR/swap.conf"
  [ -n "$SWAP_FILE" ] && [ -f "$SWAP_FILE" ] || return 0
  case "$(df -T "$SWAP_FILE" 2>/dev/null | awk 'NR == 2 {print $2}')" in
    ext4|ext3|vfat) swapon "$SWAP_FILE" && echo "Swap file in use: $SWAP_FILE" ;;
    *) echo "No swap file on this kind of file system: $SWAP_FILE" ;;
  esac
  return 0
}
# What was put aside comes back, some seconds, while the menu already answers.
swap_off() {
  [ -n "$SWAP_FILE" ] && grep -q "^$SWAP_FILE " /proc/swaps && (swapoff "$SWAP_FILE" >/dev/null 2>&1 &)
  return 0
}
