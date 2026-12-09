package dev.textcraft.build;

import net.minecraft.block.Block;
import net.minecraft.block.BlockState;
import net.minecraft.block.DispenserBlock;
import net.minecraft.block.DoorBlock;
import net.minecraft.block.FenceGateBlock;
import net.minecraft.block.HopperBlock;
import net.minecraft.block.NoteBlock;
import net.minecraft.block.PistonBlock;
import net.minecraft.block.PoweredRailBlock;
import net.minecraft.block.RedstoneLampBlock;
import net.minecraft.block.RedstoneWireBlock;
import net.minecraft.block.TrapdoorBlock;
import net.minecraft.block.entity.BlockEntity;
import net.minecraft.entity.Entity;
import net.minecraft.nbt.NbtCompound;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.Clearable;
import net.minecraft.util.math.BlockPos;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.UUID;

/**
 * A list of block changes applied a slice per tick. While placing it records what it replaced (state and
 * block-entity data), so the change can be undone with {@link #undoJob()}.
 */
public class PlaceJob {
    /** Notify clients, but no neighbour updates or shape updates: states are placed exactly as given. */
    private static final int FLAGS = 2 | 16;

    public record Op(BlockPos pos, BlockState state, NbtCompound nbt) {}

    public final ServerWorld world;
    public final UUID player;
    public final String label;
    private final List<Op> ops;
    private final boolean record;
    private final List<Op> replaced = new ArrayList<>();
    private final Set<BlockPos> seen = new HashSet<>();
    private int next = 0;
    /** True while more ops may still arrive (a streamed build); the job is done only once it is closed. */
    private boolean open = false;
    /** Set once this job's build is complete: what /refine needs to change it (null for undo jobs). */
    public TextcraftBuild.Built built;
    /** Entities this build spawned (armor stands, animals): removed again when the build is undone. */
    public final List<UUID> entities = new ArrayList<>();

    public PlaceJob(ServerWorld world, UUID player, String label, List<Op> ops, boolean record) {
        this.world = world;
        this.player = player;
        this.label = label;
        this.ops = ops;
        this.record = record;
    }

    public boolean done() {
        return !open && next >= ops.size();
    }

    /** Keep the job alive while ops are still streaming in. */
    public void setOpen(boolean open) {
        this.open = open;
    }

    public void add(Op op) {
        ops.add(op);
    }

    public int total() {
        return ops.size();
    }

    public int progress() {
        return next;
    }

    /** Apply up to `budget` changes; returns how many it used. */
    public int step(int budget) {
        int used = 0;
        while (used < budget && next < ops.size()) {
            Op op = ops.get(next++);
            used++;
            if (!world.isInBuildLimit(op.pos())) continue;
            BlockState old = world.getBlockState(op.pos());
            BlockEntity oldBe = world.getBlockEntity(op.pos());
            // recorded even when unchanged: an animation changes these positions later, and undo must put them back
            if (record && seen.add(op.pos())) {
                replaced.add(new Op(op.pos(), old, oldBe == null ? null : oldBe.createNbtWithIdentifyingData()));
            }
            if (old == op.state() && op.nbt() == null) continue;
            if (oldBe != null) Clearable.clear(oldBe); // no item drops from replaced containers
            world.setBlockState(op.pos(), op.state(), FLAGS);
            if (op.nbt() != null) {
                BlockEntity be = world.getBlockEntity(op.pos());
                if (be != null) {
                    be.readNbt(op.nbt());
                    be.markDirty();
                }
            }
        }
        return used;
    }

    /** Blocks that make or react to redstone power. TNT is left out so a decorative stack is never lit here. */
    static boolean isRedstone(BlockState s) {
        Block b = s.getBlock();
        return s.emitsRedstonePower() || b instanceof PistonBlock || b instanceof RedstoneLampBlock
                || b instanceof DispenserBlock || b instanceof HopperBlock || b instanceof NoteBlock
                || b instanceof DoorBlock || b instanceof TrapdoorBlock || b instanceof FenceGateBlock
                || b instanceof PoweredRailBlock;
    }

    /**
     * Blocks are placed without neighbour updates, which leaves redstone inert: dust stays unconnected and
     * nothing checks whether it is powered. Once the whole build is placed, connect the dust and give each
     * redstone part one update, as if a block next to it had just changed, so levers light lamps and powered
     * pistons extend. Returns how many power sources and dust blocks the build has (0: no circuit to speak of).
     */
    public int settle() {
        List<BlockPos> parts = new ArrayList<>();
        for (BlockPos pos : seen) {
            if (isRedstone(world.getBlockState(pos))) parts.add(pos);
        }
        for (BlockPos pos : parts) { // first all the dust shapes, so power then flows along finished lines
            BlockState s = world.getBlockState(pos);
            if (!(s.getBlock() instanceof RedstoneWireBlock)) continue;
            BlockState shaped = Block.postProcessState(s, world, pos);
            if (shaped != s) world.setBlockState(pos, shaped, FLAGS);
        }
        for (BlockPos pos : parts) {
            BlockState s = world.getBlockState(pos); // an earlier update may have changed or removed it
            if (isRedstone(s)) world.updateNeighbor(pos, s.getBlock(), pos);
        }
        return (int) parts.stream().filter(p -> world.getBlockState(p).emitsRedstonePower()).count();
    }

    /** Remove the entities this build spawned (those in loaded chunks). */
    public void removeEntities() {
        for (UUID id : entities) {
            Entity e = world.getEntity(id);
            if (e != null) e.discard();
        }
        entities.clear();
    }

    /** A job that puts back everything this job has changed so far (newest first); the build's entities go now. */
    public PlaceJob undoJob() {
        removeEntities();
        List<Op> back = new ArrayList<>(replaced);
        java.util.Collections.reverse(back);
        return new PlaceJob(world, player, "undo " + label, back, false);
    }
}
