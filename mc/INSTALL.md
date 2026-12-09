# Install guide: Minecraft + the `/build` mod

This guide starts from nothing: no Minecraft, no mods. At the end you can type `/build a stone watchtower` in a world
and watch it go up in front of you. It takes about 20–30 minutes, most of it downloads.

There are three pieces:

| piece | what it is | where it runs |
|---|---|---|
| Minecraft Java 1.20.1 + Fabric | the game, plus the loader that runs mods | your computer |
| the textcraft mod (`textcraft-build-0.1.0.jar`) | adds the `/build` command and places the blocks | inside Minecraft |
| the build server (`mc/server.py`) | runs the model (on a Modal GPU, or locally with MLX) and the generated program | your computer, in a terminal |

The commands below are for macOS. Windows paths are given where they differ.

---

## 1. Minecraft Java Edition

1. Buy **Minecraft: Java & Bedrock Edition** at https://www.minecraft.net/ (one purchase covers both; you need the
   **Java** one). Sign in with your Microsoft account.
2. Download and install the **Minecraft Launcher** from https://www.minecraft.net/download and sign in.
3. Install version **1.20.1** (the model was trained on 1.20.1's blocks, and the mod is built for exactly 1.20.1):
   1. In the launcher, choose **Minecraft: Java Edition** → **Installations** tab → **New installation**.
   2. Name it `1.20.1`, set **Version** to **release 1.20.1**, then **Create**.
   3. Press **Play** on it once and wait until the title screen appears, so the game files are downloaded. Then quit.

## 2. Fabric Loader (lets Minecraft run mods)

1. Download the **Fabric Installer** from https://fabricmc.net/use/installer/ (the macOS/Windows build, or the
   universal `.jar`).
2. Run it. On the **Client** tab:
   - Minecraft Version: **1.20.1**
   - Loader Version: the newest (0.16.x or later)
   - Launcher Location: leave the default
3. Click **Install**. The launcher now has an installation named **fabric-loader-1.20.1**.
4. Start that installation once from the launcher and quit at the title screen. This creates the `mods` folder:
   - macOS: `~/Library/Application Support/minecraft/mods/`
   - Windows: `%APPDATA%\.minecraft\mods\` (paste into the Explorer address bar)

## 3. Fabric API (a library the mod needs)

1. Open https://modrinth.com/mod/fabric-api/versions?g=1.20.1&l=fabric
2. Download the newest **1.20.1** version, a file named like `fabric-api-0.92.x+1.20.1.jar`.
3. Move it into the `mods` folder from step 2.

## 4. Build the textcraft mod

You need the repo and Java 17 (only for building the jar; Minecraft brings its own Java to play).

```bash
git clone https://github.com/tnguyen2002/textcraft.git
cd textcraft
```

Install JDK 17 (macOS, with [Homebrew](https://brew.sh)):

```bash
brew install openjdk@17
```

On Windows, install a JDK 17 such as https://adoptium.net/temurin/releases/?version=17 and use `gradlew.bat`
instead of `./gradlew` below.

Build the jar (the first build downloads Minecraft's code and takes a few minutes):

```bash
cd mc/mod
JAVA_HOME=/opt/homebrew/opt/openjdk@17 ./gradlew build
```

Copy it into the `mods` folder:

```bash
cp build/libs/textcraft-build-0.1.0.jar ~/Library/Application\ Support/minecraft/mods/
cd ../..
```

The `mods` folder should now hold exactly these two files (version numbers can differ):

```
fabric-api-0.92.x+1.20.1.jar
textcraft-build-0.1.0.jar
```

## 5. The build server

The mod sends your description to a server on your computer at `http://127.0.0.1:8765`, which runs the model.
Pick one backend.

### Install the Python side (both backends)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repo root:

```bash
uv sync
```

### Option A: Modal (fast, costs money while the GPU runs)

A build takes ~15 s once the GPU is up; the GPU costs ~$4.29/hour while it runs and stops by itself 2 minutes after
your last build. See the cost table in [README.md](README.md#what-a-build-costs-modal-backend).

1. Make a Modal account at https://modal.com and log in from the terminal:

   ```bash
   uv run modal setup
   ```

2. The student is the base `Qwen/Qwen3.5-4B`, which the GPU app downloads from Hugging Face the first time it
   starts (to the account's `textcraft` volume, created on deploy; if the deploy says the volume is missing,
   run `uv run modal volume create textcraft --version 2` first). No checkpoint has to be copied.
3. Deploy the GPU app (once, and again after editing `mc/modal_app.py`; deploying costs nothing):

   ```bash
   uv run modal deploy mc/modal_app.py
   ```

4. Start the server and leave this terminal open while you play:

   ```bash
   uv run python -m mc.server
   ```

   If you have several Modal profiles, choose one with `MODAL_PROFILE=<profile>` in front of both commands.

### Option B: MLX on an Apple Silicon Mac (free, slower)

A small build takes about a minute, and no Modal account is needed. Download an MLX copy of the base Qwen3.5-4B
from [Hugging Face](https://huggingface.co/mlx-community/Qwen3.5-4B-bf16) once (~9 GB), then start the server:

```bash
uv run hf download mlx-community/Qwen3.5-4B-bf16 --local-dir ~/textcraft-models/qwen3.5-4b-mlx
```

```bash
uv run python -m mc.server --backend mlx --mlx-model ~/textcraft-models/qwen3.5-4b-mlx
```

### Check that the server is up

```bash
curl -s localhost:8765/health
```

It should print something like `{"ok": true, "backend": "modal", "gpu_on": false}`.

### Optional: start the server automatically at login (macOS)

Instead of keeping a terminal open, run the server as a LaunchAgent. Save this as
`~/Library/LaunchAgents/com.textcraft.buildserver.plist`, replacing `/path/to/textcraft` with your repo folder,
`your-profile` with your Modal profile, and `/opt/homebrew/bin/uv` with the output of `which uv`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.textcraft.buildserver</string>
  <key>WorkingDirectory</key><string>/path/to/textcraft</string>
  <key>ProgramArguments</key>
  <array>
    <string>/opt/homebrew/bin/uv</string><string>run</string><string>python</string>
    <string>-m</string><string>mc.server</string><string>--backend</string><string>modal</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>MODAL_PROFILE</key><string>your-profile</string>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>/tmp/textcraft-buildserver.log</string>
  <key>StandardErrorPath</key><string>/tmp/textcraft-buildserver.log</string>
</dict>
</plist>
```

Load it (it then also starts at every login):

```bash
launchctl load ~/Library/LaunchAgents/com.textcraft.buildserver.plist
```

Restart it after changing the server code:

```bash
launchctl kickstart -k gui/$(id -u)/com.textcraft.buildserver
```

Stop it for good:

```bash
launchctl unload ~/Library/LaunchAgents/com.textcraft.buildserver.plist
```

The idle server costs nothing: the Modal GPU only starts when Minecraft asks for a build or a warm-up.

## 6. Play

1. In the launcher, choose the **fabric-loader-1.20.1** installation and press **Play**. The title screen's
   bottom-left corner shows the Fabric version, and **Mods** lists *Textcraft Build* and *Fabric API*.
2. **Singleplayer → Create New World**:
   - **Game Mode: Creative**
   - **Allow Cheats: ON** (`/build` needs operator permission, like `/fill`)
   - optional: **More World Options → World Type: Superflat**, easiest for a first try

   In an existing world without cheats: **Esc → Open to LAN → Allow Cheats: ON → Start LAN World**.
3. When you join, the mod starts the GPU (Modal backend). Wait for **"textcraft: GPU ready"** in chat (about 2–3 minutes from cold),
   then stand on flat ground facing open space and type:

   ```
   /build a cozy medieval cottage with a thatched roof and a small garden
   ```

   The blocks stream in a few blocks in front of you, facing you.

Commands:

| command | |
|---|---|
| `/build <description>` | a build up to 128 blocks across (the one size) |
| `/build teacher refs <description>` | written by Claude after it is shown three pictures found by web image search; needs the Anthropic and Tavily keys |
| `/build animate <description>` | an animated build written by the teacher (e.g. a windmill whose sails turn); needs the Anthropic key |
| `/refine <change>` | change your last build (e.g. `/refine add a chimney`); can be repeated |
| `/build undo` | take back your last build or refinement (up to 5; also stops a build in progress) |
| `/build warm` | start the GPU now |
| `/build gpu on` / `/build gpu off` | keep the GPU running (no cold starts, ~$4.29/hour) / let it stop |

Settings (server URL, pre-warm on join, streaming, distance, …) are in `config/textcraft-build.json` in the
Minecraft folder; see [README.md](README.md#config).

## Troubleshooting

| symptom | fix |
|---|---|
| no **Mods** button / mod missing | you started plain 1.20.1: pick the **fabric-loader-1.20.1** installation |
| game crashes at start mentioning `fabric-api` | Fabric API is missing from `mods`, or it is not a **1.20.1** build |
| `Unknown or incomplete command` | the world has cheats off: open to LAN with *Allow Cheats: ON* |
| "Build server unreachable at http://127.0.0.1:8765" | the server is not running: start it (step 5) and check `curl -s localhost:8765/health` |
| the first build takes minutes | that is the GPU cold start (Modal); later builds take ~15 s. Use `/build gpu on` to avoid it |
| build is inside a hill | it clears its bounding box, but stands where you face: face open ground; `/build undo` restores it |
| `./gradlew build` fails with a Java version error | set `JAVA_HOME` to a JDK **17**, as in step 4 |

## Uninstall

- Delete `textcraft-build-0.1.0.jar` (and Fabric API, if nothing else uses it) from the `mods` folder.
- Stop the server (close its terminal, or unload the LaunchAgent).
- Remove the Modal app: `uv run modal app stop textcraft-build`.

Builds already placed stay in your worlds; they are ordinary blocks once saved.
