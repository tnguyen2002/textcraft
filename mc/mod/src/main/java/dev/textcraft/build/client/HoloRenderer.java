package dev.textcraft.build.client;

import com.mojang.blaze3d.systems.RenderSystem;
import dev.textcraft.build.HoloNet;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderContext;
import net.minecraft.block.BlockRenderType;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.block.entity.BlockEntity;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gl.VertexBuffer;
import net.minecraft.client.render.BufferBuilder;
import net.minecraft.client.render.GameRenderer;
import net.minecraft.client.render.RenderLayer;
import net.minecraft.client.render.VertexConsumer;
import net.minecraft.client.render.VertexConsumerProvider;
import net.minecraft.client.render.WorldRenderer;
import net.minecraft.client.render.VertexFormat;
import net.minecraft.client.render.VertexFormats;
import net.minecraft.client.render.block.BlockRenderManager;
import net.minecraft.client.util.math.MatrixStack;
import net.minecraft.client.world.ClientWorld;
import net.minecraft.fluid.FluidState;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Direction;
import net.minecraft.util.math.Vec3d;
import net.minecraft.util.math.random.Random;
import net.minecraft.world.BlockRenderView;
import net.minecraft.world.biome.ColorResolver;
import net.minecraft.world.chunk.light.LightingProvider;

import java.util.HashMap;
import java.util.Map;

/**
 * Draws a /build batch candidate as a ghost build, like a schematic preview: its blocks' own models, textures and
 * colours, see-through and evenly lit, standing where the build would be placed, inside a thin outline of its
 * bounding box. Each candidate's mesh is built once into
 * a vertex buffer (again at most once a second while it is still streaming in), with faces between two of its own
 * blocks left out, so even large builds draw cheaply.
 */
final class HoloRenderer {
    /** Full block and sky light, so a hologram glows the same by day, by night and underground. */
    private static final int FULL_BRIGHT = 0xF000F0;
    private static final BufferBuilder BUILDER = new BufferBuilder(1 << 21);

    static final class Candidate {
        final Map<BlockPos, BlockState> blocks = new HashMap<>();
        byte status = HoloNet.WRITING;
        String note = "";
        boolean dirty;
        long lastBuild;
        VertexBuffer mesh;
        BlockPos anchor = BlockPos.ORIGIN; // the mesh's vertices are relative to this, for float precision
        int[] box; // the blocks' bounding box relative to the anchor: minX, minY, minZ, maxX, maxY, maxZ

        void close() {
            if (mesh != null) mesh.close();
            mesh = null;
        }
    }

    static final class Batch {
        final String prompt;
        final Candidate[] candidates;
        int shown;

        Batch(int count, String prompt) {
            this.prompt = prompt;
            candidates = new Candidate[count];
            for (int i = 0; i < count; i++) candidates[i] = new Candidate();
        }

        void close() {
            for (Candidate c : candidates) c.close();
        }
    }

    static void render(WorldRenderContext ctx, Batch batch) {
        Candidate c = batch.candidates[batch.shown];
        long now = System.currentTimeMillis();
        // while a candidate streams in, rebuild at most once a second; once finished, at once
        if (c.dirty && (c.mesh == null || c.status != HoloNet.WRITING || now - c.lastBuild > 1000)) rebuild(c, now);
        if (c.mesh == null) return;

        Vec3d cam = ctx.camera().getPos();
        MatrixStack m = ctx.matrixStack();
        m.push();
        m.translate(c.anchor.getX() - cam.x, c.anchor.getY() - cam.y, c.anchor.getZ() - cam.z);
        RenderLayer layer = RenderLayer.getTranslucent();
        layer.startDrawing();
        RenderSystem.depthMask(false); // see-through: the ghost's far side shows through its near side
        c.mesh.bind();
        c.mesh.draw(m.peek().getPositionMatrix(), ctx.projectionMatrix(), GameRenderer.getRenderTypeTranslucentProgram());
        VertexBuffer.unbind();
        layer.endDrawing(); // restores the depth mask
        if (c.box != null) { // the outline of the space the build will take
            VertexConsumerProvider.Immediate lines = MinecraftClient.getInstance().getBufferBuilders().getEntityVertexConsumers();
            WorldRenderer.drawBox(m, lines.getBuffer(RenderLayer.getLines()), c.box[0], c.box[1], c.box[2],
                    c.box[3] + 1, c.box[4] + 1, c.box[5] + 1, 0.55f, 0.8f, 1f, 0.9f);
            lines.draw(RenderLayer.getLines());
        }
        m.pop();
    }

    private static void rebuild(Candidate c, long now) {
        c.dirty = false;
        c.lastBuild = now;
        MinecraftClient mc = MinecraftClient.getInstance();
        if (mc.world == null || c.blocks.isEmpty()) {
            c.close();
            return;
        }
        c.anchor = c.blocks.keySet().iterator().next();
        int[] box = {Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE};
        for (BlockPos p : c.blocks.keySet()) {
            int x = p.getX() - c.anchor.getX(), y = p.getY() - c.anchor.getY(), z = p.getZ() - c.anchor.getZ();
            box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y); box[2] = Math.min(box[2], z);
            box[3] = Math.max(box[3], x); box[4] = Math.max(box[4], y); box[5] = Math.max(box[5], z);
        }
        c.box = box;
        View view = new View(c.blocks, mc.world);
        BlockRenderManager blocks = mc.getBlockRenderManager();
        Tint out = new Tint(BUILDER);
        MatrixStack ms = new MatrixStack();
        Random random = Random.create();
        BUILDER.begin(VertexFormat.DrawMode.QUADS, VertexFormats.POSITION_COLOR_TEXTURE_LIGHT_NORMAL);
        for (Map.Entry<BlockPos, BlockState> e : c.blocks.entrySet()) {
            BlockState st = e.getValue();
            // only blocks drawn from a model: water, chests, signs and the like are drawn other ways and are left out
            if (st.getRenderType() != BlockRenderType.MODEL) continue;
            BlockPos p = e.getKey();
            ms.push();
            ms.translate(p.getX() - c.anchor.getX(), p.getY() - c.anchor.getY(), p.getZ() - c.anchor.getZ());
            try {
                blocks.renderBlock(st, p, view, ms, out, true, random);
            } catch (RuntimeException ignored) { // one odd block must not lose the whole hologram
            }
            ms.pop();
        }
        BufferBuilder.BuiltBuffer built = BUILDER.endNullable();
        if (built == null) {
            c.close();
            return;
        }
        if (c.mesh == null) c.mesh = new VertexBuffer(VertexBuffer.Usage.STATIC);
        c.mesh.bind();
        c.mesh.upload(built);
        VertexBuffer.unbind();
    }

    /** The candidate as a world for the block renderer: its own blocks for face culling, the real world for light and tint. */
    private record View(Map<BlockPos, BlockState> blocks, ClientWorld world) implements BlockRenderView {
        @Override public float getBrightness(Direction direction, boolean shaded) { return world.getBrightness(direction, shaded); }
        @Override public LightingProvider getLightingProvider() { return world.getLightingProvider(); }
        @Override public int getColor(BlockPos pos, ColorResolver resolver) { return world.getColor(pos, resolver); }
        @Override public BlockEntity getBlockEntity(BlockPos pos) { return null; }
        @Override public BlockState getBlockState(BlockPos pos) { return blocks.getOrDefault(pos, Blocks.AIR.getDefaultState()); }
        @Override public FluidState getFluidState(BlockPos pos) { return getBlockState(pos).getFluidState(); }
        @Override public int getHeight() { return world.getHeight(); }
        @Override public int getBottomY() { return world.getBottomY(); }
    }

    /** Passes vertices on with their true colours (and the model's face shading), translucent and fully lit. */
    private record Tint(VertexConsumer out) implements VertexConsumer {
        private static final float MIX = 0f, CR = 0f, CG = 0f, CB = 0f, ALPHA = 0.6f;

        private static float t(float v, float cyan) { return v * (1 - MIX) + cyan * MIX; }

        @Override
        public void vertex(float x, float y, float z, float r, float g, float b, float a, float u, float v,
                           int overlay, int light, float nx, float ny, float nz) {
            out.vertex(x, y, z, t(r, CR), t(g, CG), t(b, CB), ALPHA, u, v, overlay, FULL_BRIGHT, nx, ny, nz);
        }

        @Override public VertexConsumer vertex(double x, double y, double z) { out.vertex(x, y, z); return this; }
        @Override public VertexConsumer color(int r, int g, int b, int a) {
            out.color((int) (t(r / 255f, CR) * 255), (int) (t(g / 255f, CG) * 255), (int) (t(b / 255f, CB) * 255), (int) (ALPHA * 255));
            return this;
        }
        @Override public VertexConsumer texture(float u, float v) { out.texture(u, v); return this; }
        @Override public VertexConsumer overlay(int u, int v) { out.overlay(u, v); return this; }
        @Override public VertexConsumer light(int u, int v) { out.light(FULL_BRIGHT & 0xFFFF, FULL_BRIGHT >> 16); return this; }
        @Override public VertexConsumer normal(float x, float y, float z) { out.normal(x, y, z); return this; }
        @Override public void next() { out.next(); }
        @Override public void fixedColor(int r, int g, int b, int a) { out.fixedColor(r, g, b, a); }
        @Override public void unfixColor() { out.unfixColor(); }
    }
}
