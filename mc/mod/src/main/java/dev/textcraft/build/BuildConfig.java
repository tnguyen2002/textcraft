package dev.textcraft.build;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import net.fabricmc.loader.api.FabricLoader;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** config/textcraft-build.json, written with defaults on first start. */
public class BuildConfig {
    /** The local build server (mc/server.py in the textcraft repo). */
    public String serverUrl = "http://127.0.0.1:8765";
    /** Place blocks while the model is still writing the program (false: wait, then place the whole build,
     *  centred on its real footprint). */
    public boolean stream = true;
    /** Start the model's GPU when you join a world, so the first /build streams almost at once. Costs a cold
     *  start (~$0.10-0.20 on Modal) each time you join, plus idle GPU time until you build. */
    public boolean prewarmOnJoin = true;
    /** Size used when the command names none: large (64) or xlarge (128 blocks max edge). */
    public String defaultSize = "xlarge";
    /** Empty blocks between the player and the near side of the build. */
    public int gap = 3;
    /** Clear existing blocks (terrain, trees) inside the build's bounding box, so rooms are not full of dirt. */
    public boolean clearArea = true;
    /** After a build is placed, connect its redstone dust and power its circuits (false: leave redstone inert,
     *  exactly as placed). */
    public boolean redstoneUpdates = true;
    /** Block changes per server tick; lower it if big builds lag the server. */
    public int blocksPerTick = 4000;
    /** Seconds to wait for the server in non-streaming mode. A cold start on Modal takes about 4 minutes. */
    public int timeoutSeconds = 420;
    /** How many builds per player /build undo can take back. */
    public int undoDepth = 5;

    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    public static BuildConfig load() {
        Path path = FabricLoader.getInstance().getConfigDir().resolve("textcraft-build.json");
        BuildConfig cfg = new BuildConfig();
        try {
            if (Files.exists(path)) {
                BuildConfig read = GSON.fromJson(Files.readString(path), BuildConfig.class);
                if (read != null) cfg = read;
                if (!"large".equals(cfg.defaultSize) && !"xlarge".equals(cfg.defaultSize))
                    cfg.defaultSize = "xlarge"; // small and medium are gone; an old config may still name one
            }
            Files.writeString(path, GSON.toJson(cfg)); // add any new fields with their defaults
        } catch (IOException | RuntimeException e) {
            TextcraftBuild.LOG.warn("could not read/write {}: {}", path, e.toString());
        }
        return cfg;
    }
}
