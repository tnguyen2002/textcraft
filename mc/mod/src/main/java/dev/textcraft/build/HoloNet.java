package dev.textcraft.build;

import net.minecraft.util.Identifier;

/**
 * The packets behind /build batch holograms. The server sends a player's candidate builds to their client, which
 * draws the one being looked at as a translucent projection where the build would stand; the client sends back
 * which candidate to place, or that the batch is discarded.
 *
 * <p>Server to client, on {@link #HOLO}: a byte op, then
 * <ul>
 *   <li>{@link #BEGIN}: varint candidate count, string prompt</li>
 *   <li>{@link #DIFF}: varint slot, varint n, n × long removed position, varint m, m × (long position, varint raw
 *       block state id)</li>
 *   <li>{@link #STATUS}: varint slot, byte {@link #WRITING} / {@link #DONE} / {@link #FAILED}, string note</li>
 *   <li>{@link #END}: no more holograms (one was placed, or the batch was discarded)</li>
 * </ul>
 * Client to server, on {@link #ACTION}: a byte ({@link #PLACE} then varint slot, or {@link #DISCARD}).
 */
public final class HoloNet {
    public static final Identifier HOLO = new Identifier("textcraft-build", "holo");
    public static final Identifier ACTION = new Identifier("textcraft-build", "holo_action");

    public static final byte BEGIN = 0, DIFF = 1, STATUS = 2, END = 3;
    public static final byte WRITING = 0, DONE = 1, FAILED = 2;
    public static final byte PLACE = 0, DISCARD = 1;

    /** Most block entries in one DIFF packet, well under the 1 MiB custom payload limit. */
    public static final int MAX_PER_PACKET = 40_000;

    private HoloNet() {}
}
