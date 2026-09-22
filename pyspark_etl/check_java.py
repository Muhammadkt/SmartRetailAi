import os
import subprocess

print("JAVA_HOME =", os.environ.get("JAVA_HOME"))

result = subprocess.run(
    ["java", "-version"],
    capture_output=True,
    text=True
)

print(result.stderr)