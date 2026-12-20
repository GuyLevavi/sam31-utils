export LD_LIBRARY_PATH=/k/usr/lib/x86_64-linux-gnu:/k/lib/x86_64-linux-gnu
L=/k/usr/lib/x86_64-linux-gnu
roots="/k/usr/bin/Xkasmvnc /k/usr/bin/xkbcomp /k/usr/bin/openbox /k/usr/bin/kasmvncpasswd"
for s in libxcb-cursor.so.0 libxkbcommon-x11.so.0 libxcb-icccm.so.4 libxcb-image.so.0 libxcb-keysyms.so.1 libxcb-render-util.so.0 libxcb-xinerama.so.0 libxcb-shape.so.0 libxcb-randr.so.0 libxcb-xkb.so.1 libxcb-xfixes.so.0 libxcb-shm.so.0 libxcb-sync.so.1 libX11-xcb.so.1 libSM.so.6 libICE.so.6 libEGL.so.1 libGL.so.1 libfontconfig.so.1 libdbus-1.so.3 libxkbcommon.so.0 libxcb-render.so.0 libxcb-glx.so.0 libXi.so.6 libXrender.so.1 libXcursor.so.1 libXrandr.so.2 libXinerama.so.1 libfreetype.so.6; do roots="$roots $L/$s"; done
for r in $roots; do echo "$r"; ldd "$r" | awk '/=> \/k\//{print $3}'; done | sort -u > /out/keep.txt
file /k/usr/bin/kasmvncpasswd | cut -c1-120
ldd /k/usr/bin/Xkasmvnc /k/usr/bin/openbox | grep 'not found'
wc -l < /out/keep.txt
