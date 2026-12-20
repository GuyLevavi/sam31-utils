set -e
export DEBIAN_FRONTEND=noninteractive
dpkg-query -W -f '${Package}\n' | sort > /tmp/before
apt-get -o APT::Sandbox::User=root update -qq
mkdir -p /tmp/a/partial; apt-get -o APT::Sandbox::User=root -o Dir::Cache::archives=/tmp/a install -yq --no-install-recommends /dl/kasmvncserver_ubuntu_noble_1.5.2_amd64.deb \
  openbox libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 \
  libxcb-xinerama0 libxcb-shape0 libxcb-randr0 libxcb-xkb1 libxcb-xfixes0 libxcb-shm0 libxcb-sync1 libsm6 libice6 \
  libegl1 libgl1 libfontconfig1 libdbus-1-3 libxkbcommon0 >/tmp/apt.log 2>&1 || echo "(configure errors ignored: only the package list is needed)"
dpkg-query -W -f '${Package}\n' | sort > /tmp/after
comm -13 /tmp/before /tmp/after | grep -v '^kasmvncserver$' | grep -vE '^(perl|perl-modules.*|libperl.*|lib.*-perl|ssl-cert|procps|openssl|xauth|libdatetime.*|libgdbm.*|libproc2-0|libyaml-tiny-perl|netbase|tzdata|ucf|libncurses.*|libsystemd-shared)$' > /dl/debs/PACKAGES.txt
cd /dl/debs; apt-get -o APT::Sandbox::User=root download $(cat PACKAGES.txt) >/dev/null 2>&1
wc -l < PACKAGES.txt; ls *.deb | wc -l; du -sh .
