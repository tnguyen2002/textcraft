package dev.textcraft.build;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.block.Block;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.registry.Registries;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.state.property.Property;
import net.minecraft.text.Text;
import net.minecraft.util.BlockRotation;
import net.minecraft.util.Formatting;
import net.minecraft.util.Identifier;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Direction;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

/**
 * /build [small|medium|large] <description>: asks the local textcraft build server for a build and places it
 * in front of the player, facing them. /build undo takes back the last build.
 */
public class TextcraftBuild implements ModInitializer {
    public static final Logger LOG = LoggerFactory.getLogger("textcraft-build");

    private static BuildConfig config;
    private static final HttpClient HTTP = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();

    /** A request waiting for the server, with where the player stood when they asked. */
    private record Pending(String prompt, String size, ServerWorld world, BlockPos pos, Direction facing,
                           long startMs, long[] lastNotice) {}

    private static final Map<UUID, Pending> pending = new HashMap<>();
    private static final List<PlaceJob> jobs = new ArrayList<>();
    private static final Map<UUID, Deque<PlaceJob>> history = new HashMap<>();

    @Override
    public void onInitialize() {
        config = BuildConfig.load();
        CommandRegistrationCallback.EVENT.register((dispatcher, registries, env) -> register(dispatcher));
        ServerTickEvents.END_SERVER_TICK.register(TextcraftBuild::tick);
        LOG.info("textcraft-build: server {}", config.serverUrl);
    }

    private static void register(CommandDispatcher<ServerCommandSource> d) {
        var root = CommandManager.literal("build").requires(s -> s.hasPermissionLevel(2));
        root.then(CommandManager.literal("undo").executes(TextcraftBuild::undo));
        for (String size : new String[]{"small", "medium", "large"}) {
            root.then(CommandManager.literal(size).then(CommandManager.argument("description", StringArgumentType.greedyString())
                    .executes(c -> request(c, size))));
        }
        root.then(CommandManager.argument("description", StringArgumentType.greedyString())
                .executes(c -> request(c, config.defaultSize)));
        d.register(root);
    }

    // ---- request -------------------------------------------------------------------------------------------

    private static int request(CommandContext<ServerCommandSource> c, String size) throws CommandSyntaxException {
        ServerCommandSource src = c.getSource();
        ServerPlayerEntity player = src.getPlayerOrThrow();
        String prompt = StringArgumentType.getString(c, "description").trim();
        if (pending.containsKey(player.getUuid())) {
            src.sendError(Text.literal("You already have a build being generated; wait for it to finish."));
            return 0;
        }
        Pending p = new Pending(prompt, size, src.getWorld(), player.getBlockPos(), player.getHorizontalFacing(),
                System.currentTimeMillis(), new long[]{System.currentTimeMillis()});
        pending.put(player.getUuid(), p);
        src.sendFeedback(() -> Text.literal("Generating a " + size + " build: ").formatted(Formatting.GRAY)
                .append(Text.literal(prompt).formatted(Formatting.WHITE)), false);

        JsonObject body = new JsonObject();
        body.addProperty("prompt", prompt);
        body.addProperty("size", size);
        HttpRequest req = HttpRequest.newBuilder(URI.create(config.serverUrl.replaceAll("/+$", "") + "/build"))
                .timeout(Duration.ofSeconds(config.timeoutSeconds))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body.toString()))
                .build();
        MinecraftServer server = src.getServer();
        UUID id = player.getUuid();
        HTTP.sendAsync(req, HttpResponse.BodyHandlers.ofString()).whenComplete((resp, err) -> server.execute(() -> {
            Pending mine = pending.remove(id);
            if (mine == null) return;
            ServerPlayerEntity pl = server.getPlayerManager().getPlayer(id);
            if (err != null) {
                Throwable cause = err.getCause() != null ? err.getCause() : err;
                tell(pl, Text.literal("Build server unreachable at " + config.serverUrl + " (" + cause.getClass().getSimpleName()
                        + "). Is `uv run python -m mc.server` running?").formatted(Formatting.RED));
                return;
            }
            try {
                place(pl, id, mine, JsonParser.parseString(resp.body()).getAsJsonObject());
            } catch (RuntimeException e) {
                LOG.error("bad build reply", e);
                tell(pl, Text.literal("Could not use the server's reply: " + e).formatted(Formatting.RED));
            }
        }));
        return 1;
    }

    private static void place(ServerPlayerEntity player, UUID id, Pending p, JsonObject r) {
        if (!r.has("ok") || !r.get("ok").getAsBoolean()) {
            String err = r.has("error") ? r.get("error").getAsString() : "unknown error";
            tell(player, Text.literal("Generation failed: " + err + ". Try again or rephrase.").formatted(Formatting.RED));
            return;
        }
        BlockRotation rot = switch (p.facing()) { // turn the build's south (+z) side, usually its front, to the player
            case SOUTH -> BlockRotation.CLOCKWISE_180;
            case EAST -> BlockRotation.CLOCKWISE_90;
            case WEST -> BlockRotation.COUNTERCLOCKWISE_90;
            default -> BlockRotation.NONE;
        };

        JsonArray pal = r.getAsJsonArray("palette");
        BlockState[] states = new BlockState[pal.size()];
        int unknown = 0;
        for (int i = 0; i < states.length; i++) {
            states[i] = parseState(pal.get(i).getAsString());
            if (states[i] == null) unknown++;
            else states[i] = states[i].rotate(rot);
        }

        JsonArray blocks = r.getAsJsonArray("blocks");
        int n = blocks.size();
        int[][] rel = new int[n][4];
        int minX = Integer.MAX_VALUE, maxX = Integer.MIN_VALUE, minZ = Integer.MAX_VALUE, maxZ = Integer.MIN_VALUE, maxY = 0;
        for (int i = 0; i < n; i++) {
            JsonArray b = blocks.get(i).getAsJsonArray();
            int x = b.get(0).getAsInt(), y = b.get(1).getAsInt(), z = b.get(2).getAsInt();
            int rx, rz;
            switch (rot) {
                case CLOCKWISE_90 -> { rx = -z; rz = x; }
                case CLOCKWISE_180 -> { rx = -x; rz = -z; }
                case COUNTERCLOCKWISE_90 -> { rx = z; rz = -x; }
                default -> { rx = x; rz = z; }
            }
            rel[i] = new int[]{rx, y, rz, b.get(3).getAsInt()};
            minX = Math.min(minX, rx); maxX = Math.max(maxX, rx);
            minZ = Math.min(minZ, rz); maxZ = Math.max(maxZ, rz);
            maxY = Math.max(maxY, y);
        }
        if (n == 0) {
            tell(player, Text.literal("The model returned an empty build.").formatted(Formatting.RED));
            return;
        }

        // origin: the build's y = 0 layer at the player's feet, centred in front of them, `gap` blocks away
        BlockPos at = p.pos();
        int g = config.gap + 1;
        int ox, oz;
        switch (p.facing()) {
            case SOUTH -> { ox = at.getX() - Math.floorDiv(minX + maxX, 2); oz = at.getZ() + g - minZ; }
            case EAST -> { oz = at.getZ() - Math.floorDiv(minZ + maxZ, 2); ox = at.getX() + g - minX; }
            case WEST -> { oz = at.getZ() - Math.floorDiv(minZ + maxZ, 2); ox = at.getX() - g - maxX; }
            default -> { ox = at.getX() - Math.floorDiv(minX + maxX, 2); oz = at.getZ() - g - maxZ; }
        }
        int oy = at.getY();

        List<PlaceJob.Op> ops = new ArrayList<>();
        Set<BlockPos> filled = new HashSet<>();
        List<PlaceJob.Op> build = new ArrayList<>(n);
        for (int[] b : rel) {
            BlockState s = b[3] < states.length ? states[b[3]] : null;
            if (s == null) continue;
            BlockPos pos = new BlockPos(ox + b[0], oy + b[1], oz + b[2]);
            filled.add(pos);
            build.add(new PlaceJob.Op(pos, s, null));
        }
        build.sort((a, b) -> Integer.compare(a.pos().getY(), b.pos().getY())); // bottom up
        if (config.clearArea) { // empty the bounding box first, top down, so terrain doesn't fill the rooms
            ServerWorld w = p.world();
            for (int y = oy + maxY; y >= oy; y--)
                for (int x = ox + minX; x <= ox + maxX; x++)
                    for (int z = oz + minZ; z <= oz + maxZ; z++) {
                        BlockPos pos = new BlockPos(x, y, z);
                        if (!filled.contains(pos) && !w.getBlockState(pos).isAir())
                            ops.add(new PlaceJob.Op(pos, Blocks.AIR.getDefaultState(), null));
                    }
        }
        ops.addAll(build);

        PlaceJob job = new PlaceJob(p.world(), id, p.prompt(), ops, true);
        jobs.add(job);

        JsonObject info = r.has("info") ? r.getAsJsonObject("info") : new JsonObject();
        StringBuilder msg = new StringBuilder("Placing " + build.size() + " blocks");
        if (info.has("bbox")) {
            JsonArray bb = info.getAsJsonArray("bbox");
            msg.append(" (").append(bb.get(0)).append("×").append(bb.get(1)).append("×").append(bb.get(2)).append(")");
        }
        if (info.has("seconds")) msg.append(", generated in ").append(Math.round(info.get("seconds").getAsDouble())).append("s");
        if (info.has("cost_usd") && info.get("cost_usd").getAsDouble() > 0)
            msg.append(String.format(Locale.ROOT, ", ~$%.3f GPU", info.get("cost_usd").getAsDouble()));
        msg.append(". /build undo removes it.");
        tell(player, Text.literal(msg.toString()).formatted(Formatting.GREEN));
        if (unknown > 0) tell(player, Text.literal(unknown + " unknown block type(s) skipped.").formatted(Formatting.YELLOW));
        if (info.has("passed_filters") && !info.get("passed_filters").getAsBoolean())
            tell(player, Text.literal("Note: no candidate passed the quality checks; this is the best that ran.").formatted(Formatting.YELLOW));
    }

    /** "oak_stairs[facing=east,half=top]" -> BlockState; unknown properties/values are ignored, unknown blocks -> null. */
    static BlockState parseState(String s) {
        int br = s.indexOf('[');
        String name = (br < 0 ? s : s.substring(0, br)).trim();
        Identifier id = Identifier.tryParse(name.contains(":") ? name : "minecraft:" + name);
        if (id == null || !Registries.BLOCK.containsId(id)) return null;
        Block block = Registries.BLOCK.get(id);
        BlockState state = block.getDefaultState();
        if (br >= 0 && s.endsWith("]")) {
            for (String kv : s.substring(br + 1, s.length() - 1).split(",")) {
                String[] parts = kv.split("=", 2);
                if (parts.length != 2) continue;
                Property<?> prop = block.getStateManager().getProperty(parts[0].trim());
                if (prop != null) state = with(state, prop, parts[1].trim());
            }
        }
        return state;
    }

    private static <T extends Comparable<T>> BlockState with(BlockState s, Property<T> prop, String value) {
        return prop.parse(value).map(v -> s.with(prop, v)).orElse(s);
    }

    // ---- undo ----------------------------------------------------------------------------------------------

    private static int undo(CommandContext<ServerCommandSource> c) throws CommandSyntaxException {
        ServerPlayerEntity player = c.getSource().getPlayerOrThrow();
        UUID id = player.getUuid();
        PlaceJob running = jobs.stream().filter(j -> j.player.equals(id) && !j.label.startsWith("undo ")).findFirst().orElse(null);
        PlaceJob target;
        if (running != null) {
            jobs.remove(running); // stop placing and take back what was placed so far
            target = running;
        } else {
            Deque<PlaceJob> h = history.get(id);
            target = h == null ? null : h.pollFirst();
        }
        if (target == null) {
            c.getSource().sendError(Text.literal("Nothing to undo."));
            return 0;
        }
        jobs.add(target.undoJob());
        c.getSource().sendFeedback(() -> Text.literal("Undoing: " + target.label).formatted(Formatting.GRAY), false);
        return 1;
    }

    // ---- ticking -------------------------------------------------------------------------------------------

    private static void tick(MinecraftServer server) {
        long now = System.currentTimeMillis();
        for (Map.Entry<UUID, Pending> e : pending.entrySet()) { // progress notes while the model works
            Pending p = e.getValue();
            if (now - p.lastNotice()[0] >= 30_000) {
                p.lastNotice()[0] = now;
                long secs = (now - p.startMs()) / 1000;
                String hint = secs < 60 ? " (the first build after a pause also starts the GPU, ~4 min)" : "";
                tell(server.getPlayerManager().getPlayer(e.getKey()),
                        Text.literal("Still generating… " + secs + "s" + hint).formatted(Formatting.GRAY));
            }
        }
        int budget = Math.max(1, config.blocksPerTick);
        Iterator<PlaceJob> it = jobs.iterator();
        while (it.hasNext() && budget > 0) {
            PlaceJob job = it.next();
            budget -= job.step(budget);
            if (job.done()) {
                it.remove();
                ServerPlayerEntity pl = server.getPlayerManager().getPlayer(job.player);
                if (job.label.startsWith("undo ")) {
                    tell(pl, Text.literal("Undo finished.").formatted(Formatting.GRAY));
                } else {
                    Deque<PlaceJob> h = history.computeIfAbsent(job.player, k -> new ArrayDeque<>());
                    h.addFirst(job);
                    while (h.size() > Math.max(1, config.undoDepth)) h.pollLast();
                    tell(pl, Text.literal("Build finished.").formatted(Formatting.GREEN));
                }
            }
        }
    }

    private static void tell(ServerPlayerEntity player, Text text) {
        if (player != null) player.sendMessage(text, false);
    }
}
