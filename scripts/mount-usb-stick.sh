#!/bin/bash
# mount-usb-stick.sh - mount the ext4 USB stick at /mnt/llama-stick at boot.
# Skips gracefully if the stick is not plugged in.

UUID=93cc4e83-7e3a-4374-97ca-5365fbefc82d
MP=/mnt/llama-stick
OWNER=owner

DEV=$(blkid -U "$UUID")
if [ -z "$DEV" ]; then
    echo "USB stick ($UUID) not present - skipping"
    exit 0
fi

mkdir -p "$MP"
if mountpoint -q "$MP"; then
    echo "$MP already mounted"
else
    mount "$DEV" "$MP" || { echo "Failed to mount $DEV"; exit 1; }
    echo "Mounted $DEV at $MP"
fi
chown "$OWNER:$OWNER" "$MP"
