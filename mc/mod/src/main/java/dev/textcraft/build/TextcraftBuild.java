package dev.textcraft.build;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.builder.ArgumentBuilder;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.fabric.api.networking.v1.PacketByteBufs;
import net.fabricmc.fabric.api.networking.v1.ServerPlayConnectionEvents;
import net.fabricmc.fabric.api.networking.v1.ServerPlayNetworking;
import net.minecraft.block.Block;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.entity.Entity;
import net.minecraft.entity.EntityType;
import net.minecraft.nbt.NbtCompound;
import net.minecraft.nbt.NbtFloat;
import net.minecraft.nbt.NbtList;
import net.minecraft.nbt.StringNbtReader;
import net.minecraft.network.PacketByteBuf;
import net.minecraft.registry.Registries;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.state.property.Property;
import net.minecraft.text.ClickEvent;
import net.minecraft.text.HoverEvent;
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
import java.util.stream.Stream;

/**
 * /build <description>: asks the local textcraft build server for a build (always the xlarge size, up to 128
 * blocks on every axis, the only size the student is trained on) and places it
 * in front of the player, facing them. By default blocks appear while the model is still writing the program
 * (/build/stream). /build undo takes back the last build, or stops and takes back one in progress.
 * /build batch <count> ...: the same request built `count` times at once, so several of the model's completions
 * can be compared. With the mod on the player's client too (singleplayer), the candidates are not placed: each is
 * shown as a hologram where the build would stand, one at a time; ←/→ switch between them, Enter places the one
 * shown (/build pick <n> does the same) and Backspace discards them all (/build discard). Without the mod on the
 * client they are placed side by side in a row, left to right, each a build of its own for /build undo. A prompt
 * rewrite is made once and shared by all of them.
 * /refine [teacher] <description>: asks for a change to the player's last build. The model is given the program
 * behind it and writes code that runs after it; only the blocks that change are placed, as a step of its own
 * for /build undo. It can be used again and again on the same build.
 */
public class TextcraftBuild implements ModInitializer {
    public static final Logger LOG = LoggerFactory.getLogger("textcraft-build");

    /** The DSL grid is 64 blocks; builds sit around its centre, so a streamed build is anchored there. */
    private static final int GRID_CENTRE = 32;
    /** The most builds one /build batch makes. */
    private static final int MAX_BATCH = 8;
    /** The one build size: the student is trained on xlarge requests only, so the command takes no size. */
    private static final String SIZE = "xlarge";
    private static final int SIZE_EDGE = 128;

    private static BuildConfig config;
    private static final HttpClient HTTP = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(5)).build();
    private static volatile String backend = ""; // "mlx" or "modal", from the build server
    private static volatile boolean gpuOn = false; // this game turned the GPU on with /build gpu on

    /**
     * A finished build, kept on its PlaceJob so /refine can change it: the request and the program behind it,
     * where grid (0, 0, 0) is in the world, and every block it has there. For a refined build `prompt` is
     * still the first request and `program` holds the code of every refinement so far.
     */
    record Built(String prompt, String size, String model, String program, int ox, int oy, int oz,
                 Direction facing, Map<BlockPos, BlockState> desired, int[] box) {}

    /** One /build or /refine in flight: where the player stood, and (once streaming) what has been placed. */
    private static final class Request {
        final UUID id; // the player
        final UUID key = UUID.randomUUID(); // this request in `pending` (a batch has several per player)
        final int slot, of; // /build batch: this is build `slot` (from 0, left to right) of `of`; otherwise 0 of 1
        final String prompt, size;
        final Built base; // /refine: the build being changed (null for /build)
        final String label; // names the job in /build undo
        final String model; // "" for the server's default (the student), "teacher", "agent", "base" or "sft"
        final ServerWorld world;
        final BlockPos pos;
        final Direction facing;
        final BlockRotation rot;
        final long startMs;
        long lastNotice;
        boolean cancelled;
        volatile Stream<String> lines;
        // streaming state (server thread only)
        PlaceJob job;
        int ox, oy, oz;
        final Map<BlockPos, BlockState> desired = new HashMap<>();
        final Map<String, BlockState> states = new HashMap<>();
        int[] box; // cleared region so far: minX, maxX, minY, maxY, minZ, maxZ (world coordinates)
        int unknown;
        // a hologram candidate of /build batch: its blocks are only collected (and sent to the player's client)
        // until the player picks it; `reply` keeps the final event for placing it then
        boolean holo;
        JsonObject reply;
        byte status = HoloNet.WRITING;

        Request(UUID id, String prompt, String size, String model, ServerWorld world, BlockPos pos, Direction facing,
                Built base, int slot, int of) {
            this.id = id;
            this.slot = slot;
            this.of = of;
            this.base = base;
            this.label = base == null ? prompt : "refine: " + prompt;
            if (base != null) { // same place and blocks as the build being changed
                ox = base.ox();
                oy = base.oy();
                oz = base.oz();
                desired.putAll(base.desired());
                box = base.box() == null ? null : base.box().clone();
            }
            this.prompt = prompt;
            this.size = size;
            this.model = model;
            this.world = world;
            this.pos = pos;
            this.facing = facing;
            this.rot = rotationFor(facing);
            this.startMs = this.lastNotice = System.currentTimeMillis();
        }
    }

    private static final Map<UUID, Request> pending = new HashMap<>(); // by Request.key
    private static final List<PlaceJob> jobs = new ArrayList<>();
    private static final Map<UUID, Deque<PlaceJob>> history = new HashMap<>();
    /** /build batch candidates shown as holograms, by player, in slot order. */
    private static final Map<UUID, List<Request>> holos = new HashMap<>();

    @Override
    public void onInitialize() {
        config = BuildConfig.load();
        CommandRegistrationCallback.EVENT.register((dispatcher, registries, env) -> register(dispatcher));
        ServerTickEvents.END_SERVER_TICK.register(TextcraftBuild::tick);
        ServerLifecycleEvents.SERVER_STOPPING.register(server -> { // closing the world: don't leave the GPU billing
            if (gpuOn) setGpuBlocking(false);
        });
        ServerPlayConnectionEvents.JOIN.register((handler, sender, server) -> {
            if (config.prewarmOnJoin) warm(server, handler.player.getUuid(), false);
        });
        ServerPlayConnectionEvents.DISCONNECT.register((handler, server) -> discardHolos(handler.player.getUuid(), false));
        ServerPlayNetworking.registerGlobalReceiver(HoloNet.ACTION, (server, player, handler, buf, sender) -> {
            byte op = buf.readByte();
            int slot = op == HoloNet.PLACE ? buf.readVarInt() : -1;
            server.execute(() -> {
                if (op == HoloNet.PLACE) pick(server, player, slot);
                else if (discardHolos(player.getUuid(), true)) tell(player, Text.literal("Candidates discarded.").formatted(Formatting.GRAY));
            });
        });
        LOG.info("textcraft-build: server {} (stream={})", config.serverUrl, config.stream);
    }

    private static void register(CommandDispatcher<ServerCommandSource> d) {
        var root = CommandManager.literal("build").requires(s -> s.hasPermissionLevel(2));
        root.then(CommandManager.literal("undo").executes(TextcraftBuild::undo));
        // /build pick <n>, /build discard: what Enter and Backspace do for /build batch holograms
        root.then(CommandManager.literal("pick").then(CommandManager.argument("n", IntegerArgumentType.integer(1, MAX_BATCH))
                .executes(c -> pick(c.getSource().getServer(), c.getSource().getPlayerOrThrow(), IntegerArgumentType.getInteger(c, "n") - 1))));
        root.then(CommandManager.literal("discard").executes(c -> {
            if (discardHolos(c.getSource().getPlayerOrThrow().getUuid(), true)) {
                c.getSource().sendFeedback(() -> Text.literal("Candidates discarded.").formatted(Formatting.GRAY), false);
                return 1;
            }
            c.getSource().sendError(Text.literal("No candidates to discard."));
            return 0;
        }));
        root.then(CommandManager.literal("gpu")
                .then(CommandManager.literal("on").executes(c -> gpu(c, true)))
                .then(CommandManager.literal("off").executes(c -> gpu(c, false))));
        root.then(CommandManager.literal("warm").executes(c -> {
            warm(c.getSource().getServer(), c.getSource().getPlayerOrThrow().getUuid(), true);
            return 1;
        }));
        // /build [improve] [teacher|agent|base|sft] <description>
        //   no model word: the server's default, the Ministral student (SFT then GRPO); base: the Qwen student
        //   before training; sft: the distilled Qwen student
        //   improve: an LLM first rewrites the description into a more detailed one (off without the word)
        //   refs (or teacher refs): Claude, first shown three pictures found by web image search (off without the word)
        //   teacher: Claude; agent: Claude, which is then shown
        //   renders of its build and revises it
        // /build batch <count> [improve] [model] <description>: `count` builds of the request at once, in a row
        for (boolean batch : new boolean[]{false, true}) {
            ArgumentBuilder<ServerCommandSource, ?> base = batch
                    ? CommandManager.argument("count", IntegerArgumentType.integer(2, MAX_BATCH)) : root;
            for (boolean improve : new boolean[]{true, false}) {
                ArgumentBuilder<ServerCommandSource, ?> top = improve ? CommandManager.literal("improve") : base;
                for (String model : new String[]{"teacher", "agent", "base", "sft", ""}) {
                    ArgumentBuilder<ServerCommandSource, ?> node = model.isEmpty() ? top : CommandManager.literal(model);
                    node.then(CommandManager.argument("description", StringArgumentType.greedyString())
                            .executes(c -> request(c, SIZE, model, improve, batch, false, false)));
                    // /build refs <description> and /build teacher refs <description>: web reference pictures
                    // first. Only Claude is shown pictures, so refs alone also means the teacher.
                    if (model.equals("teacher") || model.isEmpty())
                        (model.isEmpty() ? top : node).then(CommandManager.literal("refs").then(CommandManager.argument("description", StringArgumentType.greedyString())
                                .executes(c -> request(c, SIZE, "teacher", improve, batch, false, true))));
                    if (!model.isEmpty()) top.then(node);
                }
                if (improve) base.then(top);
            }
            if (batch) root.then(CommandManager.literal("batch").then(base));
        }
        // /build animate [teacher|base|sft] <description>: an animated build (the teacher unless another
        // model is named); the frames play in a loop from a command block under the build
        var animate = CommandManager.literal("animate");
        for (String model : new String[]{"teacher", "base", "sft", ""}) {
            var node = model.isEmpty() ? animate : CommandManager.literal(model);
            String m = model.isEmpty() ? "teacher" : model;
            node.then(CommandManager.argument("description", StringArgumentType.greedyString())
                    .executes(c -> request(c, SIZE, m, false, false, true, false)));
            if (!model.isEmpty()) animate.then(node);
        }
        root.then(animate);
        d.register(root);
        // /refine [teacher] <description>: change the last build; teacher: have Claude write the change,
        // whichever model made the build (without it, the model that made the build)
        var refine = CommandManager.literal("refine").requires(s -> s.hasPermissionLevel(2));
        refine.then(CommandManager.literal("teacher").then(CommandManager.argument("description", StringArgumentType.greedyString())
                .executes(c -> refine(c, "teacher"))));
        refine.then(CommandManager.argument("description", StringArgumentType.greedyString()).executes(c -> refine(c, null)));
        d.register(refine);
    }

    // ---- geometry ------------------------------------------------------------------------------------------

    /** Turn the build's south (+z) side, usually its front, toward a player looking `facing`. */
    private static BlockRotation rotationFor(Direction facing) {
        return switch (facing) {
            case SOUTH -> BlockRotation.CLOCKWISE_180;
            case EAST -> BlockRotation.CLOCKWISE_90;
            case WEST -> BlockRotation.COUNTERCLOCKWISE_90;
            default -> BlockRotation.NONE;
        };
    }

    /** (x, z) rotated about the origin the way BlockState.rotate turns facings. */
    private static int[] rotXZ(BlockRotation rot, int x, int z) {
        return switch (rot) {
            case CLOCKWISE_90 -> new int[]{-z, x};
            case CLOCKWISE_180 -> new int[]{-x, -z};
            case COUNTERCLOCKWISE_90 -> new int[]{z, -x};
            default -> new int[]{x, z};
        };
    }

    // ---- warm-up -------------------------------------------------------------------------------------------

    /** Ask the build server to start the model's GPU now, so the first /build doesn't wait for a cold start. */
    private static void warm(MinecraftServer server, UUID player, boolean loud) {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url("/warm"))).timeout(Duration.ofSeconds(30))
                .POST(HttpRequest.BodyPublishers.noBody()).build();
        HTTP.sendAsync(req, HttpResponse.BodyHandlers.ofString()).whenComplete((resp, err) -> server.execute(() -> {
            ServerPlayerEntity pl = server.getPlayerManager().getPlayer(player);
            if (err != null) {
                if (loud) tell(pl, Text.literal("Build server unreachable at " + config.serverUrl).formatted(Formatting.RED));
                return;
            }
            try {
                JsonObject o = JsonParser.parseString(resp.body()).getAsJsonObject();
                if (o.has("backend")) backend = o.get("backend").getAsString();
                if (o.has("message") && (loud || "modal".equals(backend)))
                    tell(pl, Text.literal("textcraft: " + o.get("message").getAsString()).formatted(Formatting.GRAY));
                if ("modal".equals(backend)) waitReady(server, player);
            } catch (RuntimeException e) {
                LOG.warn("warm-up reply: {}", e.toString());
            }
        }));
    }

    /** Wait (off the server thread) until the GPU is up, then say so in chat. */
    private static void waitReady(MinecraftServer server, UUID player) {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url("/warm"))).timeout(Duration.ofMinutes(8))
                .header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString("{\"wait\": true}")).build();
        HTTP.sendAsync(req, HttpResponse.BodyHandlers.ofString()).whenComplete((resp, err) -> server.execute(() -> {
            ServerPlayerEntity pl = server.getPlayerManager().getPlayer(player);
            if (err != null || resp.statusCode() != 200) {
                LOG.warn("waiting for the GPU failed: {}", err != null ? err.toString() : resp.body());
                return;
            }
            double secs = 0;
            try {
                secs = JsonParser.parseString(resp.body()).getAsJsonObject().get("seconds").getAsDouble();
            } catch (RuntimeException ignored) {
            }
            String idle = gpuOn ? "" : " It stops after 2 min without a build.";
            tell(pl, Text.literal(secs < 5 ? "textcraft: GPU is running: /build starts right away." + idle
                    : "textcraft: GPU ready (took " + Math.round(secs) + "s): /build starts right away." + idle)
                    .formatted(Formatting.GREEN));
        }));
    }

    /** /build gpu on|off: keep the model's GPU running (no cold starts) until turned off, or let it stop. */
    private static int gpu(CommandContext<ServerCommandSource> c, boolean on) throws CommandSyntaxException {
        MinecraftServer server = c.getSource().getServer();
        UUID player = c.getSource().getPlayerOrThrow().getUuid();
        JsonObject body = new JsonObject();
        body.addProperty("on", on);
        HttpRequest req = HttpRequest.newBuilder(URI.create(url("/gpu"))).timeout(Duration.ofSeconds(30))
                .header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body.toString())).build();
        HTTP.sendAsync(req, HttpResponse.BodyHandlers.ofString()).whenComplete((resp, err) -> server.execute(() -> {
            ServerPlayerEntity pl = server.getPlayerManager().getPlayer(player);
            if (err != null) {
                tell(pl, Text.literal("Build server unreachable at " + config.serverUrl).formatted(Formatting.RED));
                return;
            }
            try {
                JsonObject o = JsonParser.parseString(resp.body()).getAsJsonObject();
                if (!o.get("ok").getAsBoolean()) {
                    tell(pl, Text.literal("Could not switch the GPU: " + o.get("error").getAsString()).formatted(Formatting.RED));
                    return;
                }
                gpuOn = o.get("on").getAsBoolean();
                if (gpuOn && "modal".equals(backend.isEmpty() ? "modal" : backend)) waitReady(server, player);
                tell(pl, Text.literal("textcraft: " + o.get("message").getAsString()
                        + (gpuOn ? ". It also turns off when you close the world, or after 30 min without a build." : ""))
                        .formatted(gpuOn ? Formatting.YELLOW : Formatting.GRAY));
            } catch (RuntimeException e) {
                tell(pl, Text.literal("Could not use the server's reply: " + e).formatted(Formatting.RED));
            }
        }));
        return 1;
    }

    private static void setGpuBlocking(boolean on) {
        try {
            HttpRequest req = HttpRequest.newBuilder(URI.create(url("/gpu"))).timeout(Duration.ofSeconds(10))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString("{\"on\": " + on + "}")).build();
            HTTP.send(req, HttpResponse.BodyHandlers.ofString());
            gpuOn = on;
            LOG.info("textcraft-build: GPU {}", on ? "on" : "off");
        } catch (Exception e) {
            LOG.warn("could not turn the GPU {}: {} (the server turns it off after 30 min without a build)", on ? "on" : "off", e.toString());
        }
    }

    // ---- request -------------------------------------------------------------------------------------------

    private static String url(String path) {
        return config.serverUrl.replaceAll("/+$", "") + path;
    }

    private static boolean busy(UUID player) {
        for (Request r : pending.values()) if (r.id.equals(player)) return true;
        return false;
    }

    /** "[2/4] " in front of chat lines about one build of a batch. */
    private static String tag(Request r) {
        return r.of > 1 ? "[" + (r.slot + 1) + "/" + r.of + "] " : "";
    }

    private static int request(CommandContext<ServerCommandSource> c, String size, String model, boolean improve,
                               boolean batch, boolean animate, boolean refs) throws CommandSyntaxException {
        ServerCommandSource src = c.getSource();
        ServerPlayerEntity player = src.getPlayerOrThrow();
        String prompt = StringArgumentType.getString(c, "description").trim();
        if (!animate && prompt.toLowerCase(Locale.ROOT).startsWith("animate ")) {
            // "/build improve animate ...": the word came after another option, so it landed in the description
            animate = true;
            prompt = prompt.substring("animate ".length()).trim();
            if (model.isEmpty()) model = "teacher";
        }
        int count = batch ? IntegerArgumentType.getInteger(c, "count") : 1;
        if (busy(player.getUuid())) {
            src.sendError(Text.literal("You already have a build being generated; wait for it, or /build undo to stop it."));
            return 0;
        }
        final String prompt_ = prompt, model_ = model;
        final boolean animate_ = animate;
        // a batch is shown as holograms when the player's client has the mod to draw them
        final boolean holo = count > 1 && ServerPlayNetworking.canSend(player, HoloNet.HOLO);
        if (discardHolos(player.getUuid(), true))
            src.sendFeedback(() -> Text.literal("The earlier candidates were discarded.").formatted(Formatting.GRAY), false);
        src.sendFeedback(() -> Text.literal("Generating " + (count > 1
                        ? count + (animate_ ? " animated " : " ") + size + (holo ? " candidates as holograms" : " builds side by side")
                        : (animate_ ? "an animated " : "a ") + size + " build")
                        + (model_.isEmpty() ? "" : " with the " + model_ + " model")
                        + (improve ? ", improving the prompt first" : "")
                        + (refs ? ", with reference pictures from the web" : "") + ": ").formatted(Formatting.GRAY)
                .append(Text.literal(prompt_).formatted(Formatting.WHITE)), false);

        MinecraftServer server = src.getServer();
        Direction facing = player.getHorizontalFacing();
        Direction right = facing.rotateYClockwise();
        int edge = SIZE_EDGE;
        int pitch = edge + Math.max(4, edge / 4); // a batch stands in a row across the player's view, centred
        String share = UUID.randomUUID().toString();
        List<Request> cands = new ArrayList<>();
        if (holo) {
            holos.put(player.getUuid(), cands);
            PacketByteBuf buf = PacketByteBufs.create();
            buf.writeByte(HoloNet.BEGIN);
            buf.writeVarInt(count);
            buf.writeString(prompt);
            ServerPlayNetworking.send(player, HoloNet.HOLO, buf);
        }
        for (int slot = 0; slot < count; slot++) {
            // holograms all stand where a single build would; placed builds stand side by side
            BlockPos pos = holo ? player.getBlockPos() : player.getBlockPos().offset(right, Math.round((slot - (count - 1) / 2f) * pitch));
            Request r = new Request(player.getUuid(), prompt, size, model, src.getWorld(), pos, facing, null, slot, count);
            r.holo = holo;
            if (holo) cands.add(r);
            pending.put(r.key, r);
            JsonObject body = new JsonObject();
            body.addProperty("prompt", prompt);
            body.addProperty("size", size);
            if (!model.isEmpty()) body.addProperty("model", model);
            if (improve) body.addProperty("improve", true);
            if (animate) body.addProperty("animate", true);
            if (refs) body.addProperty("references", true); // the teacher is shown pictures found by web search
            if (count > 1) body.addProperty("batch", share); // the server rewrites the prompt once for all of them
            if (config.stream) startStream(server, r, body);
            else startPlain(server, r, body);
        }
        return 1;
    }

    /** The player's newest build that has not been undone: one still being placed, else the last one placed. */
    private static PlaceJob lastBuild(UUID id) {
        for (int i = jobs.size() - 1; i >= 0; i--) {
            PlaceJob j = jobs.get(i);
            if (j.player.equals(id) && j.built != null) return j;
        }
        Deque<PlaceJob> h = history.get(id);
        PlaceJob j = h == null ? null : h.peekFirst();
        return j != null && j.built != null ? j : null;
    }

    /** /refine: like /build, but the server gets the last build's program and sends back only what changes. */
    private static int refine(CommandContext<ServerCommandSource> c, String model) throws CommandSyntaxException {
        ServerCommandSource src = c.getSource();
        ServerPlayerEntity player = src.getPlayerOrThrow();
        String prompt = StringArgumentType.getString(c, "description").trim();
        if (busy(player.getUuid())) {
            src.sendError(Text.literal("You already have a build being generated; wait for it, or /build undo to stop it."));
            return 0;
        }
        PlaceJob last = lastBuild(player.getUuid());
        if (last == null) {
            src.sendError(Text.literal("Nothing to refine: make a build with /build first."));
            return 0;
        }
        Built base = last.built;
        if (base.program().contains("frame(")) {
            src.sendError(Text.literal("Refining an animated build is not supported yet: /build undo it and make a new one."));
            return 0;
        }
        String m = model != null ? model : base.model();
        Request r = new Request(player.getUuid(), prompt, base.size(), m, last.world, player.getBlockPos(), base.facing(), base, 0, 1);
        pending.put(r.key, r);
        src.sendFeedback(() -> Text.literal("Refining \"" + base.prompt() + "\"" + (m.isEmpty() ? "" : " with the " + m + " model")
                + ": ").formatted(Formatting.GRAY).append(Text.literal(prompt).formatted(Formatting.WHITE)), false);

        JsonObject body = new JsonObject();
        body.addProperty("prompt", prompt);
        body.addProperty("size", base.size());
        if (!m.isEmpty()) body.addProperty("model", m);
        JsonObject of = new JsonObject();
        of.addProperty("program", base.program());
        of.addProperty("prompt", base.prompt());
        body.add("refine", of);
        MinecraftServer server = src.getServer();
        if (config.stream) startStream(server, r, body);
        else startPlain(server, r, body);
        return 1;
    }

    /** The request's build is complete (its last ops are queued): keep what /refine needs, and tell the player. */
    private static void finished(ServerPlayerEntity pl, Request r, JsonObject reply) {
        if (reply.has("program"))
            r.job.built = new Built(r.base != null ? r.base.prompt() : r.prompt, r.size, r.model,
                    reply.get("program").getAsString(), r.ox, r.oy, r.oz, r.facing, r.desired, r.box);
        r.job.setOpen(false);
        tell(pl, Text.literal(tag(r)).formatted(Formatting.GRAY)
                .append(summary(reply.has("info") ? reply.getAsJsonObject("info") : new JsonObject(), r.desired.size(), r.base != null)));
        if (r.unknown > 0) tell(pl, Text.literal(tag(r) + r.unknown + " unknown block type(s) skipped.").formatted(Formatting.YELLOW));
    }

    private static void startStream(MinecraftServer server, Request r, JsonObject body) {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url("/build/stream")))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body.toString()))
                .build(); // no overall timeout: the stream stays open while the model writes
        HTTP.sendAsync(req, HttpResponse.BodyHandlers.ofLines()).whenComplete((resp, err) -> {
            if (err != null) {
                server.execute(() -> unreachable(server, r, err));
                return;
            }
            Thread t = new Thread(() -> readStream(server, r, resp.body()), "textcraft-build-stream");
            t.setDaemon(true);
            t.start();
        });
    }

    /** Reads the event lines on its own thread and hands each to the server thread. */
    private static void readStream(MinecraftServer server, Request r, Stream<String> lines) {
        r.lines = lines;
        try (lines) {
            Iterator<String> it = lines.iterator();
            while (it.hasNext() && !r.cancelled) {
                String line = it.next();
                if (line.isBlank()) continue;
                JsonObject ev = JsonParser.parseString(line).getAsJsonObject();
                server.execute(() -> onEvent(server, r, ev));
            }
        } catch (RuntimeException e) {
            if (!r.cancelled) LOG.warn("build stream ended: {}", e.toString());
        }
        server.execute(() -> { // the stream closed without a final event (server stopped or crashed)
            if (!r.cancelled && pending.get(r.key) == r) fail(server, r, "the build server closed the connection");
        });
    }

    private static void onEvent(MinecraftServer server, Request r, JsonObject ev) {
        if (r.cancelled || pending.get(r.key) != r) return;
        String type = ev.get("type").getAsString();
        switch (type) {
            case "start" -> {
                if (ev.has("backend") && r.model.isEmpty()) backend = ev.get("backend").getAsString();
                if (r.base == null) { // a refinement keeps the anchor of the build it changes
                    int maxEdge = ev.get("max_edge").getAsInt();
                    // anchor: the grid centre lands centred in front of the player, gap + half the size limit away
                    int centre = ev.has("grid") ? ev.get("grid").getAsInt() / 2 : GRID_CENTRE; // xlarge: a 128 grid
                    int[] c = rotXZ(r.rot, centre, centre);
                    int reach = config.gap + 1 + maxEdge / 2;
                    r.ox = r.pos.getX() + r.facing.getOffsetX() * reach - c[0];
                    r.oz = r.pos.getZ() + r.facing.getOffsetZ() * reach - c[1];
                    r.oy = r.pos.getY();
                }
                if (r.holo) return; // a hologram places nothing until it is picked
                r.job = new PlaceJob(r.world, r.id, r.label, new ArrayList<>(), true);
                r.job.setOpen(true);
                jobs.add(r.job);
            }
            case "ready" -> { if (r.slot == 0) tell(server.getPlayerManager().getPlayer(r.id), Text.literal("textcraft: GPU ready after "
                    + Math.round(ev.get("seconds").getAsDouble()) + "s, building…").formatted(Formatting.GREEN)); }
            case "prompt" -> { if (r.slot == 0) tell(server.getPlayerManager().getPlayer(r.id), Text.literal("Improved prompt: ")
                    .formatted(Formatting.GRAY).append(Text.literal(ev.get("prompt").getAsString()).formatted(Formatting.WHITE))); }
            case "note" -> tell(server.getPlayerManager().getPlayer(r.id),
                    Text.literal("textcraft: " + tag(r) + ev.get("text").getAsString()).formatted(Formatting.GRAY));
            case "references" -> { if (r.slot == 0) tellReferences(server.getPlayerManager().getPlayer(r.id), ev.getAsJsonArray("items")); }
            case "blocks" -> applyDiff(r, ev);
            case "final" -> {
                if (!ev.get("ok").getAsBoolean()) {
                    String err = ev.has("error") ? ev.get("error").getAsString() : "unknown error";
                    fail(server, r, err);
                    return;
                }
                pending.remove(r.key);
                applyDiff(r, ev);
                if (r.holo) {
                    holoFinished(server, r, ev);
                    return;
                }
                animate(server, server.getPlayerManager().getPlayer(r.id), r, r.job, ev);
                spawnEntities(server.getPlayerManager().getPlayer(r.id), r, r.job, ev);
                finished(server.getPlayerManager().getPlayer(r.id), r, ev);
            }
            default -> { } // "progress": the periodic chat note covers it
        }
    }

    /** Queue one diff: removals, then clearing any newly covered part of the bounding box, then new blocks. */
    private static void applyDiff(Request r, JsonObject ev) {
        if (r.holo) {
            holoDiff(r, ev);
            return;
        }
        if (r.job == null) return;
        BlockState air = Blocks.AIR.getDefaultState();
        if (ev.has("remove")) {
            for (JsonElement e : ev.getAsJsonArray("remove")) {
                BlockPos p = worldPos(r, e.getAsJsonArray());
                if (r.desired.remove(p) != null) r.job.add(new PlaceJob.Op(p, air, null));
            }
        }
        if (!ev.has("set")) return;
        List<PlaceJob.Op> sets = new ArrayList<>();
        Set<BlockPos> incoming = new HashSet<>();
        int[] box = r.box == null ? null : r.box.clone();
        for (JsonElement e : ev.getAsJsonArray("set")) {
            JsonArray b = e.getAsJsonArray();
            String s = b.get(3).getAsString();
            BlockState st = r.states.computeIfAbsent(s, k -> {
                BlockState parsed = parseState(k);
                if (parsed == null) r.unknown++;
                return parsed == null ? air : parsed.rotate(r.rot);
            });
            if (st.isAir()) continue;
            BlockPos p = worldPos(r, b);
            sets.add(new PlaceJob.Op(p, st, null));
            incoming.add(p);
            if (box == null) box = new int[]{p.getX(), p.getX(), r.oy, p.getY(), p.getZ(), p.getZ()};
            box[0] = Math.min(box[0], p.getX()); box[1] = Math.max(box[1], p.getX());
            box[3] = Math.max(box[3], p.getY());
            box[4] = Math.min(box[4], p.getZ()); box[5] = Math.max(box[5], p.getZ());
        }
        if (config.clearArea && box != null) { // terrain inside the build's growing footprint gives way, top down
            int[] old = r.box;
            for (int y = box[3]; y >= box[2]; y--)
                for (int x = box[0]; x <= box[1]; x++)
                    for (int z = box[4]; z <= box[5]; z++) {
                        if (old != null && x >= old[0] && x <= old[1] && y >= old[2] && y <= old[3] && z >= old[4] && z <= old[5])
                            continue;
                        BlockPos p = new BlockPos(x, y, z);
                        if (!incoming.contains(p) && !r.desired.containsKey(p) && !r.world.getBlockState(p).isAir())
                            r.job.add(new PlaceJob.Op(p, air, null));
                    }
        }
        r.box = box;
        for (PlaceJob.Op op : sets) {
            r.desired.put(op.pos(), op.state());
            r.job.add(op);
        }
    }

    private static BlockPos worldPos(Request r, JsonArray b) {
        int[] xz = rotXZ(r.rot, b.get(0).getAsInt(), b.get(2).getAsInt());
        return new BlockPos(r.ox + xz[0], r.oy + b.get(1).getAsInt(), r.oz + xz[1]);
    }

    private static void unreachable(MinecraftServer server, Request r, Throwable err) {
        if (pending.get(r.key) != r) return;
        Throwable cause = err.getCause() != null ? err.getCause() : err;
        pending.remove(r.key);
        if (r.holo) holoStatus(server.getPlayerManager().getPlayer(r.id), r, HoloNet.FAILED, "build server unreachable");
        tell(server.getPlayerManager().getPlayer(r.id), Text.literal("Build server unreachable at " + config.serverUrl
                + " (" + cause.getClass().getSimpleName() + "). Is `uv run python -m mc.server` running?").formatted(Formatting.RED));
    }

    /** Generation failed: take back anything already streamed in and tell the player. */
    private static void fail(MinecraftServer server, Request r, String err) {
        pending.remove(r.key);
        r.cancelled = true;
        if (r.holo) holoStatus(server.getPlayerManager().getPlayer(r.id), r, HoloNet.FAILED, "failed: " + err);
        if (r.job != null) {
            jobs.remove(r.job);
            jobs.add(r.job.undoJob());
        }
        tell(server.getPlayerManager().getPlayer(r.id),
                Text.literal(tag(r) + "Generation failed: " + err + ". Try again or rephrase.").formatted(Formatting.RED));
    }

    /** A reply with "animation": write its frames and queue the command block that plays them (see Animator). */
    private static void animate(MinecraftServer server, ServerPlayerEntity pl, Request r, PlaceJob job, JsonObject reply) {
        if (!reply.has("animation") || job == null || r.base != null) return;
        try {
            Animator.Installed a = Animator.install(server, r.world, job, reply.getAsJsonObject("animation"),
                    b -> worldPos(r, b),
                    s -> r.states.computeIfAbsent(s, k -> {
                        BlockState parsed = parseState(k);
                        return parsed == null ? Blocks.AIR.getDefaultState() : parsed.rotate(r.rot);
                    }),
                    r.box);
            if (a != null) tell(pl, Text.literal("Animated: " + a.frames() + " frames, " + a.moving()
                    + " moving blocks, played by a command block at " + a.commandBlock().toShortString()
                    + " (under the build). Command block chat output is off (gamerule commandBlockOutput false).")
                    .formatted(Formatting.AQUA));
        } catch (Exception e) {
            LOG.error("could not install the animation", e);
            tell(pl, Text.literal("The build is placed, but its animation could not be set up: " + e).formatted(Formatting.YELLOW));
        }
    }

    /**
     * A reply with "entities" (the program's summon() calls): spawn each one, and keep it on the job so
     * /build undo removes it. Positions are grid cells (the entity stands at the cell's centre, feet at y);
     * they and the yaw turn with the build. A refinement runs the whole program again, so its entities
     * take the place of the earlier build's.
     */
    private static void spawnEntities(ServerPlayerEntity pl, Request r, PlaceJob job, JsonObject reply) {
        if (job == null) return;
        if (r.base != null) {
            Deque<PlaceJob> h = history.get(r.id);
            Stream.concat(jobs.stream(), h == null ? Stream.<PlaceJob>empty() : h.stream())
                    .filter(j -> j.built == r.base).forEach(PlaceJob::removeEntities);
        }
        if (!reply.has("entities")) return;
        float turn = switch (r.rot) {
            case CLOCKWISE_90 -> 90f;
            case CLOCKWISE_180 -> 180f;
            case COUNTERCLOCKWISE_90 -> -90f;
            default -> 0f;
        };
        int made = 0, failed = 0;
        for (JsonElement el : reply.getAsJsonArray("entities")) {
            try {
                JsonObject e = el.getAsJsonObject();
                JsonArray p = e.getAsJsonArray("pos");
                double gx = p.get(0).getAsDouble(), gz = p.get(2).getAsDouble();
                double rx, rz;
                switch (r.rot) { // as rotXZ, for fractions
                    case CLOCKWISE_90 -> { rx = -gz; rz = gx; }
                    case CLOCKWISE_180 -> { rx = -gx; rz = -gz; }
                    case COUNTERCLOCKWISE_90 -> { rx = gz; rz = -gx; }
                    default -> { rx = gx; rz = gz; }
                }
                double x = r.ox + rx + 0.5, y = r.oy + p.get(1).getAsDouble(), z = r.oz + rz + 0.5;
                NbtCompound nbt = StringNbtReader.parse(e.get("nbt").getAsString());
                nbt.putString("id", "minecraft:" + e.get("type").getAsString());
                NbtList rotation = new NbtList();
                rotation.add(NbtFloat.of(e.get("yaw").getAsFloat() + turn));
                rotation.add(NbtFloat.of(0f));
                nbt.put("Rotation", rotation);
                Entity entity = EntityType.loadEntityWithPassengers(nbt, r.world, en -> {
                    en.refreshPositionAndAngles(x, y, z, en.getYaw(), en.getPitch());
                    return en;
                });
                if (entity != null && r.world.spawnNewEntityAndPassengers(entity)) {
                    job.entities.add(entity.getUuid());
                    made++;
                } else failed++;
            } catch (Exception ex) {
                failed++;
                LOG.warn("could not spawn an entity: {}", ex.toString());
            }
        }
        if (made + failed > 0) tell(pl, Text.literal(tag(r) + made + (made == 1 ? " figure or animal placed" : " figures and animals placed")
                + (failed > 0 ? " (" + failed + " could not be spawned)" : "") + ".").formatted(Formatting.AQUA));
    }

    private static net.minecraft.text.MutableText summary(JsonObject info, int placed, boolean refined) {
        StringBuilder msg = new StringBuilder(placed + " blocks");
        if (info.has("bbox")) {
            JsonArray bb = info.getAsJsonArray("bbox");
            msg.append(" (").append(bb.get(0)).append("×").append(bb.get(1)).append("×").append(bb.get(2)).append(")");
        }
        if (info.has("seconds")) msg.append(", generated in ").append(Math.round(info.get("seconds").getAsDouble())).append("s");
        if (info.has("cost_usd") && info.get("cost_usd").getAsDouble() > 0)
            msg.append(String.format(Locale.ROOT, ", ~$%.3f %s", info.get("cost_usd").getAsDouble(),
                    info.has("backend") && "claude".equals(info.get("backend").getAsString()) ? "API" : "GPU"));
        if (info.has("warnings") && info.get("warnings").getAsInt() > 0)
            msg.append(", ").append(info.get("warnings").getAsInt()).append(" invalid block call(s) skipped");
        msg.append(refined ? ". /build undo takes this change back; /refine again for more."
                : ". /build undo removes it; /refine <change> alters it.");
        if (info.has("passed_filters") && !info.get("passed_filters").getAsBoolean())
            msg.append(" (No candidate passed the quality checks; this is the best that ran.)");
        return Text.literal(msg.toString()).formatted(Formatting.GREEN);
    }

    // ---- plain (non-streaming) mode: wait for the whole build, centre it on its real bounding box --------------

    private static void startPlain(MinecraftServer server, Request r, JsonObject body) {
        refreshBackend();
        HttpRequest req = HttpRequest.newBuilder(URI.create(url("/build")))
                .timeout(Duration.ofSeconds(config.timeoutSeconds))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body.toString()))
                .build();
        HTTP.sendAsync(req, HttpResponse.BodyHandlers.ofString()).whenComplete((resp, err) -> server.execute(() -> {
            if (err != null) {
                unreachable(server, r, err);
                return;
            }
            if (pending.get(r.key) != r) return;
            pending.remove(r.key);
            ServerPlayerEntity pl = server.getPlayerManager().getPlayer(r.id);
            try {
                JsonObject reply = JsonParser.parseString(resp.body()).getAsJsonObject();
                if (r.base != null) placeRefined(pl, r, reply);
                else placeWhole(pl, r, reply);
            } catch (RuntimeException e) {
                LOG.error("bad build reply", e);
                tell(pl, Text.literal("Could not use the server's reply: " + e).formatted(Formatting.RED));
            }
        }));
    }

    /** Ask the build server which backend it runs (best effort) so progress notes don't claim cold starts. */
    private static void refreshBackend() {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url("/health"))).timeout(Duration.ofSeconds(5)).GET().build();
        HTTP.sendAsync(req, HttpResponse.BodyHandlers.ofString()).thenAccept(resp -> {
            try {
                JsonObject o = JsonParser.parseString(resp.body()).getAsJsonObject();
                if (o.has("backend")) backend = o.get("backend").getAsString();
            } catch (RuntimeException ignored) {
            }
        });
    }

    /** /refine without streaming: the reply is the whole refined build; queue what differs from the build that stands. */
    private static void placeRefined(ServerPlayerEntity player, Request r, JsonObject resp) {
        if (!resp.has("ok") || !resp.get("ok").getAsBoolean()) {
            String err = resp.has("error") ? resp.get("error").getAsString() : "unknown error";
            tell(player, Text.literal("Generation failed: " + err + ". Try again or rephrase.").formatted(Formatting.RED));
            return;
        }
        JsonArray pal = resp.getAsJsonArray("palette");
        JsonArray set = new JsonArray();
        Set<BlockPos> kept = new HashSet<>();
        for (JsonElement e : resp.getAsJsonArray("blocks")) {
            JsonArray b = e.getAsJsonArray();
            BlockPos p = worldPos(r, b);
            kept.add(p);
            BlockState now = r.desired.get(p);
            String state = pal.get(b.get(3).getAsInt()).getAsString();
            if (now != null && now == r.states.computeIfAbsent(state, k -> {
                BlockState parsed = parseState(k);
                if (parsed == null) r.unknown++;
                return parsed == null ? Blocks.AIR.getDefaultState() : parsed.rotate(r.rot);
            })) continue; // unchanged
            JsonArray one = new JsonArray();
            one.add(b.get(0)); one.add(b.get(1)); one.add(b.get(2)); one.add(state);
            set.add(one);
        }
        r.job = new PlaceJob(r.world, r.id, r.label, new ArrayList<>(), true);
        for (BlockPos p : new ArrayList<>(r.desired.keySet())) { // blocks the refinement took away
            if (kept.contains(p)) continue;
            r.desired.remove(p);
            r.job.add(new PlaceJob.Op(p, Blocks.AIR.getDefaultState(), null));
        }
        JsonObject diff = new JsonObject();
        diff.add("set", set);
        applyDiff(r, diff);
        jobs.add(r.job);
        spawnEntities(player, r, r.job, resp);
        finished(player, r, resp);
    }

    private static void placeWhole(ServerPlayerEntity player, Request r, JsonObject resp) {
        if (resp.has("improved_prompt") && r.slot == 0) tell(player, Text.literal("Improved prompt: ").formatted(Formatting.GRAY)
                .append(Text.literal(resp.get("improved_prompt").getAsString()).formatted(Formatting.WHITE)));
        if (!resp.has("ok") || !resp.get("ok").getAsBoolean()) {
            String err = resp.has("error") ? resp.get("error").getAsString() : "unknown error";
            tell(player, Text.literal(tag(r) + "Generation failed: " + err + ". Try again or rephrase.").formatted(Formatting.RED));
            if (r.holo) holoStatus(player, r, HoloNet.FAILED, "failed: " + err);
            return;
        }
        JsonArray pal = resp.getAsJsonArray("palette");
        BlockState[] states = new BlockState[pal.size()];
        int unknown = 0;
        for (int i = 0; i < states.length; i++) {
            states[i] = parseState(pal.get(i).getAsString());
            if (states[i] == null) unknown++;
            else states[i] = states[i].rotate(r.rot);
        }
        JsonArray blocks = resp.getAsJsonArray("blocks");
        int n = blocks.size();
        if (n == 0) {
            tell(player, Text.literal(tag(r) + "The model returned an empty build.").formatted(Formatting.RED));
            if (r.holo) holoStatus(player, r, HoloNet.FAILED, "empty build");
            return;
        }
        int[][] rel = new int[n][4];
        int minX = Integer.MAX_VALUE, maxX = Integer.MIN_VALUE, minZ = Integer.MAX_VALUE, maxZ = Integer.MIN_VALUE, maxY = 0;
        for (int i = 0; i < n; i++) {
            JsonArray b = blocks.get(i).getAsJsonArray();
            int[] xz = rotXZ(r.rot, b.get(0).getAsInt(), b.get(2).getAsInt());
            int y = b.get(1).getAsInt();
            rel[i] = new int[]{xz[0], y, xz[1], b.get(3).getAsInt()};
            minX = Math.min(minX, xz[0]); maxX = Math.max(maxX, xz[0]);
            minZ = Math.min(minZ, xz[1]); maxZ = Math.max(maxZ, xz[1]);
            maxY = Math.max(maxY, y);
        }
        // the build's y = 0 layer at the player's feet, centred in front of them, `gap` blocks away
        BlockPos at = r.pos;
        int g = config.gap + 1;
        int ox, oz;
        switch (r.facing) {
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
        r.ox = ox; r.oy = oy; r.oz = oz;
        r.box = new int[]{ox + minX, ox + maxX, oy, oy + maxY, oz + minZ, oz + maxZ};
        if (r.holo) { // collect it as a hologram; it is placed if the player picks it
            for (PlaceJob.Op op : build) r.desired.put(op.pos(), op.state());
            holoSend(player, r, List.of(), new ArrayList<>(r.desired.keySet()));
            if (resp.has("references") && r.slot == 0) tellReferences(player, resp.getAsJsonArray("references"));
            holoFinished(player.getServer(), r, resp);
            return;
        }
        if (config.clearArea) { // empty the bounding box first, top down, so terrain doesn't fill the rooms
            for (int y = oy + maxY; y >= oy; y--)
                for (int x = ox + minX; x <= ox + maxX; x++)
                    for (int z = oz + minZ; z <= oz + maxZ; z++) {
                        BlockPos pos = new BlockPos(x, y, z);
                        if (!filled.contains(pos) && !r.world.getBlockState(pos).isAir())
                            ops.add(new PlaceJob.Op(pos, Blocks.AIR.getDefaultState(), null));
                    }
        }
        ops.addAll(build);
        PlaceJob job = new PlaceJob(r.world, r.id, r.label, ops, true);
        animate(player.getServer(), player, r, job, resp);
        spawnEntities(player, r, job, resp);
        if (resp.has("program")) {
            Map<BlockPos, BlockState> desired = new HashMap<>();
            for (PlaceJob.Op op : build) desired.put(op.pos(), op.state());
            job.built = new Built(r.prompt, r.size, r.model, resp.get("program").getAsString(), ox, oy, oz, r.facing,
                    desired, new int[]{ox + minX, ox + maxX, oy, oy + maxY, oz + minZ, oz + maxZ});
        }
        jobs.add(job);
        if (resp.has("references") && r.slot == 0) tellReferences(player, resp.getAsJsonArray("references"));
        tell(player, Text.literal(tag(r)).formatted(Formatting.GRAY)
                .append(summary(resp.has("info") ? resp.getAsJsonObject("info") : new JsonObject(), build.size(), false)));
        if (unknown > 0) tell(player, Text.literal(unknown + " unknown block type(s) skipped.").formatted(Formatting.YELLOW));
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

    // ---- /build batch holograms ----------------------------------------------------------------------------

    /** A streamed diff for a hologram candidate: keep its blocks (no world change) and send the change to the client. */
    private static void holoDiff(Request r, JsonObject ev) {
        List<BlockPos> removed = new ArrayList<>(), set = new ArrayList<>();
        if (ev.has("remove"))
            for (JsonElement e : ev.getAsJsonArray("remove")) {
                BlockPos p = worldPos(r, e.getAsJsonArray());
                if (r.desired.remove(p) != null) removed.add(p);
            }
        if (ev.has("set")) {
            BlockState air = Blocks.AIR.getDefaultState();
            int[] box = r.box;
            for (JsonElement e : ev.getAsJsonArray("set")) {
                JsonArray b = e.getAsJsonArray();
                BlockState st = r.states.computeIfAbsent(b.get(3).getAsString(), k -> {
                    BlockState parsed = parseState(k);
                    if (parsed == null) r.unknown++;
                    return parsed == null ? air : parsed.rotate(r.rot);
                });
                if (st.isAir()) continue;
                BlockPos p = worldPos(r, b);
                r.desired.put(p, st);
                set.add(p);
                if (box == null) box = new int[]{p.getX(), p.getX(), r.oy, p.getY(), p.getZ(), p.getZ()};
                box[0] = Math.min(box[0], p.getX()); box[1] = Math.max(box[1], p.getX());
                box[3] = Math.max(box[3], p.getY());
                box[4] = Math.min(box[4], p.getZ()); box[5] = Math.max(box[5], p.getZ());
            }
            r.box = box;
        }
        if (!removed.isEmpty() || !set.isEmpty()) holoSend(playerOf(r), r, removed, set);
    }

    private static ServerPlayerEntity playerOf(Request r) {
        return r.world.getServer().getPlayerManager().getPlayer(r.id);
    }

    /** Send one candidate's removed and set blocks (states from r.desired) in packets of at most MAX_PER_PACKET. */
    private static void holoSend(ServerPlayerEntity pl, Request r, List<BlockPos> removed, List<BlockPos> set) {
        if (pl == null || holos.get(r.id) == null || !holos.get(r.id).contains(r)) return;
        int ri = 0, si = 0;
        do {
            int nr = Math.min(removed.size() - ri, HoloNet.MAX_PER_PACKET);
            int ns = Math.min(set.size() - si, HoloNet.MAX_PER_PACKET - nr);
            PacketByteBuf buf = PacketByteBufs.create();
            buf.writeByte(HoloNet.DIFF);
            buf.writeVarInt(r.slot);
            buf.writeVarInt(nr);
            for (int i = 0; i < nr; i++) buf.writeLong(removed.get(ri++).asLong());
            buf.writeVarInt(ns);
            for (int i = 0; i < ns; i++) {
                BlockPos p = set.get(si++);
                buf.writeLong(p.asLong());
                buf.writeVarInt(Block.getRawIdFromState(r.desired.getOrDefault(p, Blocks.AIR.getDefaultState())));
            }
            ServerPlayNetworking.send(pl, HoloNet.HOLO, buf);
        } while (ri < removed.size() || si < set.size());
    }

    private static void holoStatus(ServerPlayerEntity pl, Request r, byte status, String note) {
        r.status = status;
        if (pl == null || holos.get(r.id) == null || !holos.get(r.id).contains(r)) return;
        PacketByteBuf buf = PacketByteBufs.create();
        buf.writeByte(HoloNet.STATUS);
        buf.writeVarInt(r.slot);
        buf.writeByte(status);
        buf.writeString(note);
        ServerPlayNetworking.send(pl, HoloNet.HOLO, buf);
    }

    /** A hologram candidate is complete: keep its reply for placing it, and say so. */
    private static void holoFinished(MinecraftServer server, Request r, JsonObject reply) {
        r.reply = reply;
        ServerPlayerEntity pl = server.getPlayerManager().getPlayer(r.id);
        JsonObject info = reply.has("info") ? reply.getAsJsonObject("info") : new JsonObject();
        StringBuilder note = new StringBuilder(String.format(Locale.ROOT, "%,d blocks", r.desired.size()));
        if (info.has("bbox")) {
            JsonArray bb = info.getAsJsonArray("bbox");
            note.append(" (").append(bb.get(0)).append("×").append(bb.get(1)).append("×").append(bb.get(2)).append(")");
        }
        if (reply.has("entities") && !reply.getAsJsonArray("entities").isEmpty())
            note.append(", ").append(reply.getAsJsonArray("entities").size()).append(" figures");
        holoStatus(pl, r, HoloNet.DONE, note.toString());
        List<Request> cands = holos.get(r.id);
        if (cands != null && cands.stream().allMatch(q -> q.status != HoloNet.WRITING))
            tell(pl, Text.literal("All candidates are ready: ←/→ to switch, Enter to place one (or /build pick <n>), "
                    + "Backspace to discard them (or /build discard).").formatted(Formatting.AQUA));
    }

    /** Place hologram candidate `slot` as a real build (a job of its own for /build undo) and drop the others. */
    private static int pick(MinecraftServer server, ServerPlayerEntity pl, int slot) {
        List<Request> cands = holos.get(pl.getUuid());
        if (cands == null) {
            tell(pl, Text.literal("No candidates to pick from: /build batch <count> <description> makes some.").formatted(Formatting.RED));
            return 0;
        }
        if (slot < 0 || slot >= cands.size()) {
            tell(pl, Text.literal("There are only " + cands.size() + " candidates.").formatted(Formatting.RED));
            return 0;
        }
        Request r = cands.get(slot);
        if (r.status != HoloNet.DONE || r.reply == null) {
            tell(pl, Text.literal("Candidate " + (slot + 1) + (r.status == HoloNet.FAILED ? " failed; pick another."
                    : " is still being written; wait for it.")).formatted(Formatting.YELLOW));
            return 0;
        }
        discardHolos(pl.getUuid(), true);
        BlockState air = Blocks.AIR.getDefaultState();
        List<PlaceJob.Op> ops = new ArrayList<>();
        if (config.clearArea && r.box != null) // terrain inside the build's box gives way, top down
            for (int y = r.box[3]; y >= r.box[2]; y--)
                for (int x = r.box[0]; x <= r.box[1]; x++)
                    for (int z = r.box[4]; z <= r.box[5]; z++) {
                        BlockPos p = new BlockPos(x, y, z);
                        if (!r.desired.containsKey(p) && !r.world.getBlockState(p).isAir()) ops.add(new PlaceJob.Op(p, air, null));
                    }
        List<PlaceJob.Op> build = new ArrayList<>();
        r.desired.forEach((p, st) -> build.add(new PlaceJob.Op(p, st, null)));
        build.sort((a, b) -> Integer.compare(a.pos().getY(), b.pos().getY())); // bottom up
        ops.addAll(build);
        PlaceJob job = new PlaceJob(r.world, r.id, r.label, ops, true);
        r.job = job;
        animate(server, pl, r, job, r.reply);
        spawnEntities(pl, r, job, r.reply);
        if (r.reply.has("program"))
            job.built = new Built(r.prompt, r.size, r.model, r.reply.get("program").getAsString(), r.ox, r.oy, r.oz,
                    r.facing, r.desired, r.box);
        jobs.add(job);
        tell(pl, Text.literal("Placing candidate " + (slot + 1) + "/" + cands.size() + ": ").formatted(Formatting.GRAY)
                .append(summary(r.reply.has("info") ? r.reply.getAsJsonObject("info") : new JsonObject(), r.desired.size(), false)));
        if (r.unknown > 0) tell(pl, Text.literal(r.unknown + " unknown block type(s) skipped.").formatted(Formatting.YELLOW));
        return 1;
    }

    /** Drop a player's holograms (stopping candidates still being written). False if there were none. */
    private static boolean discardHolos(UUID player, boolean tellClient) {
        List<Request> cands = holos.remove(player);
        if (cands == null) return false;
        for (Request r : cands) {
            if (pending.remove(r.key) == null) continue;
            r.cancelled = true;
            Stream<String> lines = r.lines;
            if (lines != null) lines.close();
        }
        ServerPlayerEntity pl = tellClient && !cands.isEmpty() ? playerOf(cands.get(0)) : null;
        if (pl != null) {
            PacketByteBuf buf = PacketByteBufs.create();
            buf.writeByte(HoloNet.END);
            ServerPlayNetworking.send(pl, HoloNet.HOLO, buf);
        }
        return true;
    }

    // ---- undo ----------------------------------------------------------------------------------------------

    private static int undo(CommandContext<ServerCommandSource> c) throws CommandSyntaxException {
        ServerPlayerEntity player = c.getSource().getPlayerOrThrow();
        UUID id = player.getUuid();
        if (discardHolos(id, true)) { // undo with candidates on show: discard them (stopping any still being written)
            c.getSource().sendFeedback(() -> Text.literal("Candidates discarded.").formatted(Formatting.GRAY), false);
            return 1;
        }
        List<Request> mine = pending.values().stream().filter(q -> q.id.equals(id)).toList();
        if (!mine.isEmpty()) { // builds still being generated (all of a batch): stop them, and take back whatever was streamed in
            for (Request r : mine) {
                pending.remove(r.key);
                r.cancelled = true;
                Stream<String> lines = r.lines;
                if (lines != null) lines.close();
                if (r.job != null) {
                    jobs.remove(r.job);
                    jobs.add(r.job.undoJob());
                }
            }
            c.getSource().sendFeedback(() -> Text.literal("Stopped: " + mine.get(0).prompt).formatted(Formatting.GRAY), false);
            return 1;
        }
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
        Set<UUID> told = new HashSet<>();
        for (Request r : pending.values()) { // progress notes while the model works
            if (now - r.lastNotice < 30_000) continue;
            r.lastNotice = now;
            if (!told.add(r.id)) continue; // one note per player, not one per build of a batch
            long secs = (now - r.startMs) / 1000;
            String hint;
            if (r.of > 1) hint = ", " + pending.values().stream().filter(q -> q.id.equals(r.id)).count() + " of " + r.of + " builds still being written";
            else if (!r.desired.isEmpty()) hint = ", " + r.desired.size() + " blocks so far";
            else if (secs >= 60) hint = "";
            else if (r.model.isEmpty() && ("modal".equals(backend) || backend.isEmpty() && config.stream))
                hint = " (the first build after a pause also starts the GPU, ~4 min)";
            else hint = " (large builds take a few minutes)";
            tell(server.getPlayerManager().getPlayer(r.id),
                    Text.literal("Still generating… " + secs + "s" + hint).formatted(Formatting.GRAY));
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
                    while (h.size() > Math.max(MAX_BATCH, config.undoDepth)) h.pollLast(); // a whole batch can always be undone
                    int redstone = config.redstoneUpdates ? job.settle() : 0;
                    tell(pl, Text.literal(redstone > 0 ? "Build finished; its redstone is live."
                            : "Build finished.").formatted(Formatting.GREEN));
                }
            }
        }
    }

    private static void tell(ServerPlayerEntity player, Text text) {
        if (player != null) player.sendMessage(text, false);
    }

    /** One chat line per reference picture the teacher was shown: the search query, then a link that opens it. */
    private static void tellReferences(ServerPlayerEntity player, JsonArray items) {
        if (player == null || items == null || items.isEmpty()) return;
        tell(player, Text.literal("textcraft: reference pictures shown to the model:").formatted(Formatting.GRAY));
        for (JsonElement el : items) {
            JsonObject o = el.getAsJsonObject();
            String url = o.get("url").getAsString();
            if (!url.startsWith("http://") && !url.startsWith("https://")) continue;
            tell(player, Text.literal("  " + o.get("query").getAsString() + " ").formatted(Formatting.GRAY)
                    .append(Text.literal("[open picture]").styled(st -> st.withColor(Formatting.AQUA).withUnderline(true)
                            .withClickEvent(new ClickEvent(ClickEvent.Action.OPEN_URL, url))
                            .withHoverEvent(new HoverEvent(HoverEvent.Action.SHOW_TEXT, Text.literal(url))))));
        }
    }
}
