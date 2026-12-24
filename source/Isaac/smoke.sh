d=$1
while ! grep -qs BENCH_EXIT "$d/moving.log"; do sleep 2; done
cd "$d/portable"
g++ -O3 -fopenmp -fPIC -shared rgb.cpp -o rgb.so || exit 1
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=N
app="$HOME/.local/opt/isaac-sim-6.2.0/app"
"$app/python.sh" "$d/portable/observe.py" --output "$d/reopened" --splats 0 --physics 1 --repeats 1
