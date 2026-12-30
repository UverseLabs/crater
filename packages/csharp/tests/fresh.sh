#!/bin/sh
# Installs the package from packages/csharp/dist into new apps, as somebody else
# would, and runs every example of the README there: once as usual, and once
# compiled ahead of time, where nothing can be generated at run time.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
app=$(mktemp -d)
trap 'rm -rf "$app"' EXIT
export NUGET_PACKAGES="$app/packages"
cat > "$app/nuget.config" <<END
<configuration><packageSources><add key="here" value="$root/dist" /></packageSources></configuration>
END
cd "$app"
dotnet new console -o Fresh >/dev/null
cd Fresh
dotnet add package Crater.Mesh | grep -E "error|PackageReference for" || true
# All examples are one program, in the order of the README.
awk '/^```csharp$/ { on = 1; next } /^```$/ { on = 0 } on' "$root/README.md" > examples.txt
{
  grep '^using [A-Za-z.]*;$' examples.txt
  grep -v '^using [A-Za-z.]*;$' examples.txt
  echo 'Console.WriteLine("All examples ran.");'
} > Program.cs
echo "== as usual"
dotnet run
[ "${1:-}" = quick ] && exit
echo "== compiled ahead of time"
dotnet publish -p:PublishAot=true -o out 2>&1 | grep -E "error|warning" || true
./out/Fresh
