// A cut of a kept kernel's source for warpline's `lines` test: its markers and the lines its instructions name.

//: @region entry
//: @region end
    return smem_addr(bars + words_edges + ring * 2 + buffer);
    return smem_addr(bars + list_edges
    + (ring * kDepth + buffer) * 2 + which);
//: @region table
//: @region words
//: @region list
    if (region[level] >= 0) {
    const int count = bit_count(live);
    //: @region list.stores
//: @region close
      //: @region close.values
    for (int r = 0; r < rounds; r += kBatch) {
    token[j] = load_token(from, r + j);
    source[j] = gather(base, token[j], stride);
    const SmemAddr to = (j % 2 != 0 ? odd : even) + (r + j) * kRowBytes;
    copy_if(to, source[j],
    mine && r + j < count);
    //: @region close.routing
    //: @region close.scales
  //: @region close.word
//: @region list.loop
    wait_suspended(words_edge(then), round & 1);
    const int at = entry + (held ? 1 : 0);
    const SmemAddr to = lists + (at % kDepth) * entry_bytes;
    if (at >= kDepth) {
    wait_suspended(list_edge(at % kDepth, 1),
    (at / kDepth - 1) & 1);
    const int listed = list_tile(
    staged + now * words_bytes, lane);
//: @region copy.loop
    close_slot(ring, slot);
//: @region consumers
//: @region entry
    copy_ring(ring, lane);
    list_ring(ring, lane);
