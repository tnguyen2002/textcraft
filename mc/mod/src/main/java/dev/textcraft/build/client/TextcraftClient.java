package dev.textcraft.build.client;

import dev.textcraft.build.HoloNet;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayNetworking;
import net.fabricmc.fabric.api.client.rendering.v1.HudRenderCallback;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents;
import net.fabricmc.fabric.api.networking.v1.PacketByteBufs;
import net.minecraft.block.Block;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.DrawContext;
import net.minecraft.client.option.KeyBinding;
import net.minecraft.client.util.InputUtil;
import net.minecraft.network.PacketByteBuf;
import net.minecraft.text.Text;
import net.minecraft.util.Formatting;
import net.minecraft.util.math.BlockPos;
import org.lwjgl.glfw.GLFW;

/**
 * The client side of /build batch holograms: keeps the candidates the server sends, draws the one being looked at
 * (see {@link HoloRenderer}), shows which it is at the top of the screen, and turns the keys into picks.
 * Keys (rebindable under Controls → Textcraft): ← / → switch candidate, Enter places it, Backspace discards all.
 */
public class TextcraftClient implements ClientModInitializer {
    private static KeyBinding next, previous, place, discard;
    /** The candidates on show, or null. Only touched on the client (render) thread. */
    static HoloRenderer.Batch batch;

    @Override
    public void onInitializeClient() {
        next = key("next", GLFW.GLFW_KEY_RIGHT);
        previous = key("previous", GLFW.GLFW_KEY_LEFT);
        place = key("place", GLFW.GLFW_KEY_ENTER);
        discard = key("discard", GLFW.GLFW_KEY_BACKSPACE);

        ClientPlayNetworking.registerGlobalReceiver(HoloNet.HOLO, (client, handler, buf, sender) -> {
            Runnable apply = read(buf); // read now: the buffer is released when this returns
            client.execute(apply);
        });
        ClientTickEvents.END_CLIENT_TICK.register(TextcraftClient::keys);
        WorldRenderEvents.AFTER_TRANSLUCENT.register(ctx -> { if (batch != null) HoloRenderer.render(ctx, batch); });
        HudRenderCallback.EVENT.register(TextcraftClient::hud);
        ClientPlayConnectionEvents.DISCONNECT.register((handler, client) -> client.execute(TextcraftClient::clear));
    }

    private static KeyBinding key(String name, int code) {
        return KeyBindingHelper.registerKeyBinding(new KeyBinding("key.textcraft-build." + name, InputUtil.Type.KEYSYM,
                code, "category.textcraft-build"));
    }

    private static void clear() {
        if (batch != null) batch.close();
        batch = null;
    }

    private static Runnable read(PacketByteBuf buf) {
        byte op = buf.readByte();
        switch (op) {
            case HoloNet.BEGIN -> {
                int count = buf.readVarInt();
                String prompt = buf.readString();
                return () -> {
                    clear();
                    batch = new HoloRenderer.Batch(count, prompt);
                };
            }
            case HoloNet.DIFF -> {
                int slot = buf.readVarInt();
                long[] removed = new long[buf.readVarInt()];
                for (int i = 0; i < removed.length; i++) removed[i] = buf.readLong();
                int n = buf.readVarInt();
                long[] set = new long[n];
                int[] ids = new int[n];
                for (int i = 0; i < n; i++) {
                    set[i] = buf.readLong();
                    ids[i] = buf.readVarInt();
                }
                return () -> {
                    HoloRenderer.Candidate c = candidate(slot);
                    if (c == null) return;
                    for (long p : removed) c.blocks.remove(BlockPos.fromLong(p));
                    for (int i = 0; i < n; i++) c.blocks.put(BlockPos.fromLong(set[i]), Block.getStateFromRawId(ids[i]));
                    c.dirty = true;
                };
            }
            case HoloNet.STATUS -> {
                int slot = buf.readVarInt();
                byte status = buf.readByte();
                String note = buf.readString();
                return () -> {
                    HoloRenderer.Candidate c = candidate(slot);
                    if (c == null) return;
                    c.status = status;
                    c.note = note;
                    c.dirty = true; // a finished candidate is rebuilt at once, not on the streaming throttle
                };
            }
            default -> {
                return TextcraftClient::clear; // END
            }
        }
    }

    private static HoloRenderer.Candidate candidate(int slot) {
        return batch == null || slot < 0 || slot >= batch.candidates.length ? null : batch.candidates[slot];
    }

    private static void keys(MinecraftClient client) {
        // drain the presses even with nothing on show, so an old press doesn't act on the next batch
        int step = 0;
        while (next.wasPressed()) step++;
        while (previous.wasPressed()) step--;
        boolean doPlace = false, doDiscard = false;
        while (place.wasPressed()) doPlace = true;
        while (discard.wasPressed()) doDiscard = true;
        if (batch == null || client.player == null) return;
        int n = batch.candidates.length;
        if (step != 0) batch.shown = Math.floorMod(batch.shown + step, n);
        if (doDiscard) {
            PacketByteBuf buf = PacketByteBufs.create();
            buf.writeByte(HoloNet.DISCARD);
            ClientPlayNetworking.send(HoloNet.ACTION, buf);
        } else if (doPlace) {
            PacketByteBuf buf = PacketByteBufs.create();
            buf.writeByte(HoloNet.PLACE);
            buf.writeVarInt(batch.shown);
            ClientPlayNetworking.send(HoloNet.ACTION, buf);
        }
    }

    private static void hud(DrawContext ctx, float tickDelta) {
        HoloRenderer.Batch b = batch;
        MinecraftClient mc = MinecraftClient.getInstance();
        if (b == null || mc.options.hudHidden) return;
        HoloRenderer.Candidate c = b.candidates[b.shown];
        int x = ctx.getScaledWindowWidth() / 2, y = 28;
        String state = switch (c.status) {
            case HoloNet.DONE -> c.note;
            case HoloNet.FAILED -> c.note;
            default -> c.blocks.isEmpty() ? "waiting for the model…" : String.format("writing… %,d blocks so far", c.blocks.size());
        };
        Formatting colour = c.status == HoloNet.FAILED ? Formatting.RED : c.status == HoloNet.DONE ? Formatting.AQUA : Formatting.YELLOW;
        long ready = java.util.Arrays.stream(b.candidates).filter(q -> q.status == HoloNet.DONE).count();
        ctx.drawCenteredTextWithShadow(mc.textRenderer, Text.literal("Candidate " + (b.shown + 1) + " / " + b.candidates.length)
                .formatted(Formatting.AQUA, Formatting.BOLD)
                .append(Text.literal("   " + ready + " of " + b.candidates.length + " ready").formatted(Formatting.GRAY)), x, y, 0xFFFFFF);
        small(ctx, Text.literal(state).formatted(colour), x, y + 11);
        String prompt = b.prompt.length() > 90 ? b.prompt.substring(0, 87) + "…" : b.prompt;
        small(ctx, Text.literal("\"" + prompt + "\"").formatted(Formatting.GRAY, Formatting.ITALIC), x, y + 18);
        small(ctx, Text.empty()
                .append(previous.getBoundKeyLocalizedText().copy().formatted(Formatting.WHITE))
                .append(Text.literal(" / ").formatted(Formatting.DARK_GRAY))
                .append(next.getBoundKeyLocalizedText().copy().formatted(Formatting.WHITE))
                .append(Text.literal(" switch   ").formatted(Formatting.GRAY))
                .append(place.getBoundKeyLocalizedText().copy().formatted(Formatting.WHITE))
                .append(Text.literal(" place   ").formatted(Formatting.GRAY))
                .append(discard.getBoundKeyLocalizedText().copy().formatted(Formatting.WHITE))
                .append(Text.literal(" discard all").formatted(Formatting.GRAY)), x, y + 26);
    }

    /** The smaller lines under the title (status, prompt, keys): 60% of the normal text size, centred on x. */
    private static void small(DrawContext ctx, Text text, int x, int y) {
        float s = 0.6f;
        ctx.getMatrices().push();
        ctx.getMatrices().translate(x, y, 0);
        ctx.getMatrices().scale(s, s, 1f);
        ctx.drawCenteredTextWithShadow(MinecraftClient.getInstance().textRenderer, text, 0, 0, 0xFFFFFF);
        ctx.getMatrices().pop();
    }
}
