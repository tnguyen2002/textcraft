package dev.textcraft.build;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.command.argument.BlockArgumentParser;
import net.minecraft.nbt.NbtCompound;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.WorldSavePath;
import net.minecraft.util.math.BlockPos;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;

/**
 * Plays a build's animation (the "animation" of a /build animate reply) in the world with command blocks.
 *
 * Each frame becomes a function in a datapack the mod writes into the world (datapacks/textcraft_anim): the
 * /setblock lines that turn the previous frame into this one. A tick function counts game ticks on a scoreboard
 * and calls the frame functions in turn, in a loop. One always-active repeating command block, hidden in the
 * ground under the build, runs that tick function every game tick. The animation keeps playing whenever the
 * chunk is loaded, also without the mod, and stops when the command block is removed (/build undo does).
 */
final class Animator {
    static final String PACK = "textcraft_anim";
    static final String OBJECTIVE = "tc_anim";
    private static final Random RANDOM = new Random();

    /** What install() queued and wrote, for the chat summary. */
    record Installed(String id, int frames, int moving, BlockPos commandBlock) {}

    private Animator() {}

    /**
     * Write the animation's functions, reload datapacks, and queue on `job` the first frame's state at every
     * animated position (so /build undo restores them all, whatever frame is showing) and then the command block.
     *
     * @param toWorld grid position [x, y, z, ...] -> world position (rotated and anchored like the build)
     * @param toState block state string -> rotated BlockState (air for unknown blocks)
     * @param box     the build's bounding box in the world (minX, maxX, minY, maxY, minZ, maxZ), or null
     */
    static Installed install(MinecraftServer server, ServerWorld world, PlaceJob job, JsonObject animation,
                             Function<JsonArray, BlockPos> toWorld, Function<String, BlockState> toState, int[] box)
            throws IOException {
        JsonArray framesJson = animation.getAsJsonArray("frames");
        JsonArray ticksJson = animation.getAsJsonArray("ticks");
        int n = framesJson.size();
        if (n < 2) return null;
        List<Map<BlockPos, BlockState>> frames = new ArrayList<>(n);
        int[] ticks = new int[n];
        for (int k = 0; k < n; k++) {
            Map<BlockPos, BlockState> f = new LinkedHashMap<>();
            for (JsonElement e : framesJson.get(k).getAsJsonArray()) {
                JsonArray b = e.getAsJsonArray();
                f.put(toWorld.apply(b), toState.apply(b.get(3).getAsString()));
            }
            frames.add(f);
            ticks[k] = Math.max(1, k < ticksJson.size() ? ticksJson.get(k).getAsInt() : 10);
        }

        String id = String.format(Locale.ROOT, "%08x", RANDOM.nextInt());
        String fn = "textcraft:anim_" + id;
        Path dir = server.getSavePath(WorldSavePath.DATAPACKS).resolve(PACK);
        Path functions = dir.resolve("data/textcraft/functions/anim_" + id);
        Files.createDirectories(functions);
        Path meta = dir.resolve("pack.mcmeta");
        if (!Files.exists(meta)) // pack_format 15 = Minecraft 1.20.1
            Files.writeString(meta, "{\"pack\": {\"pack_format\": 15, \"description\": \"textcraft /build animations\"}}\n");

        // frame k's function: the blocks that differ from frame k-1 (the frames loop, so frame 0 follows the last)
        for (int k = 0; k < n; k++) {
            Map<BlockPos, BlockState> cur = frames.get(k), prev = frames.get((k + n - 1) % n);
            StringBuilder sb = new StringBuilder();
            for (Map.Entry<BlockPos, BlockState> e : cur.entrySet()) {
                if (e.getValue() == prev.get(e.getKey())) continue;
                BlockPos p = e.getKey();
                sb.append("setblock ").append(p.getX()).append(' ').append(p.getY()).append(' ').append(p.getZ())
                        .append(' ').append(BlockArgumentParser.stringifyBlockState(e.getValue())).append('\n');
            }
            Files.writeString(functions.resolve("f" + k + ".mcfunction"), sb.toString());
        }
        // the clock: count ticks 0 .. total-1 and start frame k when the count reaches the frames before it
        String who = "#tc_" + id;
        int total = 0;
        for (int t : ticks) total += t;
        StringBuilder tick = new StringBuilder();
        tick.append("scoreboard players add ").append(who).append(' ').append(OBJECTIVE).append(" 1\n");
        tick.append("execute if score ").append(who).append(' ').append(OBJECTIVE).append(" matches ").append(total)
                .append(".. run scoreboard players set ").append(who).append(' ').append(OBJECTIVE).append(" 0\n");
        int start = 0;
        for (int k = 0; k < n; k++) {
            tick.append("execute if score ").append(who).append(' ').append(OBJECTIVE).append(" matches ").append(start)
                    .append(" run function ").append(fn).append("/f").append(k).append('\n');
            start += ticks[k];
        }
        Files.writeString(functions.resolve("tick.mcfunction"), tick.toString());

        ServerCommandSource src = server.getCommandSource().withSilent();
        server.getCommandManager().executeWithPrefix(src, "scoreboard objectives add " + OBJECTIVE + " dummy");
        // the function command reports "Executed N commands" to every operator each time a command block runs it,
        // which here is every tick; only this game rule stops that (TrackOutput does not)
        server.getCommandManager().executeWithPrefix(src, "gamerule commandBlockOutput false");
        server.getCommandManager().executeWithPrefix(src, "reload"); // loads the new functions (and enables the pack)

        // frame 0 at every animated position (air included), so undo records each one
        for (Map.Entry<BlockPos, BlockState> e : frames.get(0).entrySet())
            job.add(new PlaceJob.Op(e.getKey(), e.getValue(), null));
        BlockPos cb = hiddenSpot(world, box, frames.get(0).keySet().iterator().next());
        NbtCompound nbt = new NbtCompound();
        nbt.putString("Command", "function " + fn + "/tick");
        nbt.putBoolean("auto", true); // always active: runs every tick without redstone
        nbt.putBoolean("TrackOutput", false); // no chat output every tick
        job.add(new PlaceJob.Op(cb, Blocks.REPEATING_COMMAND_BLOCK.getDefaultState(), nbt));
        return new Installed(id, n, frames.get(0).size(), cb);
    }

    /** Two blocks under the middle of the build's footprint (in the ground, out of sight), above the world floor. */
    private static BlockPos hiddenSpot(ServerWorld world, int[] box, BlockPos fallback) {
        int x, y, z;
        if (box != null) {
            x = Math.floorDiv(box[0] + box[1], 2);
            z = Math.floorDiv(box[4] + box[5], 2);
            y = box[2] - 2;
        } else {
            x = fallback.getX();
            z = fallback.getZ();
            y = fallback.getY() - 2;
        }
        return new BlockPos(x, Math.max(y, world.getBottomY() + 1), z);
    }
}
