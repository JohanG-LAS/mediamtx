package mpegts

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"io"
	"net"
	"testing"
	"time"

	"github.com/asticode/go-astits"
	srt "github.com/datarhei/gosrt"
	"github.com/datarhei/gosrt/packet"
	"github.com/bluenviron/gortsplib/v5/pkg/description"
	"github.com/bluenviron/gortsplib/v5/pkg/format"
	"github.com/bluenviron/mediacommon/v2/pkg/codecs/h264"
	mcmpegts "github.com/bluenviron/mediacommon/v2/pkg/formats/mpegts"
	tscodecs "github.com/bluenviron/mediacommon/v2/pkg/formats/mpegts/codecs"

	"github.com/bluenviron/mediamtx/internal/logger"
	"github.com/bluenviron/mediamtx/internal/stream"
	"github.com/bluenviron/mediamtx/internal/unit"
)

// mockSRTConn implements srt.Conn for benchmarks (no-op).
type mockSRTConn struct{}

func (mockSRTConn) Read(_ []byte) (int, error)             { return 0, nil }
func (mockSRTConn) ReadPacket() (packet.Packet, error)     { return nil, nil }
func (mockSRTConn) Write(p []byte) (int, error)            { return len(p), nil }
func (mockSRTConn) WritePacket(_ packet.Packet) error      { return nil }
func (mockSRTConn) Close() error                           { return nil }
func (mockSRTConn) LocalAddr() net.Addr                    { return &net.UDPAddr{} }
func (mockSRTConn) RemoteAddr() net.Addr                   { return &net.UDPAddr{} }
func (mockSRTConn) SetDeadline(_ time.Time) error          { return nil }
func (mockSRTConn) SetReadDeadline(_ time.Time) error      { return nil }
func (mockSRTConn) SetWriteDeadline(_ time.Time) error     { return nil }
func (mockSRTConn) SocketId() uint32                       { return 0 }
func (mockSRTConn) PeerSocketId() uint32                   { return 0 }
func (mockSRTConn) StreamId() string                       { return "" }
func (mockSRTConn) Stats(_ *srt.Statistics)                {}
func (mockSRTConn) Version() uint32                        { return 5 }

func makeNALU(typ byte, size int) []byte {
	nalu := make([]byte, size)
	nalu[0] = typ
	rand.Read(nalu[1:])
	return nalu
}

func makeH264IDR(size int) [][]byte {
	// Valid 1920x1080 baseline SPS – long enough for h264.DTSExtractor to parse.
	sps := []byte{
		byte(h264.NALUTypeSPS),
		0x42, 0xc0, 0x28, 0xd9, 0x00, 0x78, 0x02,
		0x27, 0xe5, 0x84, 0x00, 0x00, 0x03, 0x00, 0x04,
		0x00, 0x00, 0x03, 0x00, 0xf0, 0x3c, 0x60, 0xc9, 0x20,
	}
	pps := []byte{byte(h264.NALUTypePPS), 0xce, 0x38, 0x80}
	idr := makeNALU(byte(h264.NALUTypeIDR), size)
	return [][]byte{sps, pps, idr}
}

func makeH264PFrame(size int) [][]byte {
	slice := makeNALU(byte(h264.NALUTypeNonIDR), size)
	return [][]byte{slice}
}

// generateTSData pre-generates a realistic MPEG-TS byte stream:
// 30fps H264, 1 IDR per second, rest are P-frames.
func generateTSData(seconds int) []byte {
	var buf bytes.Buffer
	mux := astits.NewMuxer(context.Background(), &buf)

	_ = mux.AddElementaryStream(astits.PMTElementaryStream{
		ElementaryPID: 256,
		StreamType:    astits.StreamTypeH264Video,
	})
	mux.SetPCRPID(256)

	pts := int64(0)
	frameDuration := int64(90000 / 30) // 3000 ticks at 90kHz

	for s := range seconds {
		for f := range 30 {
			var enc []byte
			if f == 0 {
				au := makeH264IDR(50_000) // ~50KB IDR frame
				enc, _ = h264.AnnexB(au).Marshal()
			} else {
				au := makeH264PFrame(5_000) // ~5KB P-frame
				enc, _ = h264.AnnexB(au).Marshal()
			}

			af := &astits.PacketAdaptationField{
				RandomAccessIndicator: f == 0,
				HasPCR:                f == 0 || (s == 0 && f == 1),
				PCR:                   &astits.ClockReference{Base: pts - 9000},
			}

			_, _ = mux.WriteData(&astits.MuxerData{
				PID:             256,
				AdaptationField: af,
				PES: &astits.PESData{
					Header: &astits.PESHeader{
						OptionalHeader: &astits.PESOptionalHeader{
							MarkerBits:      2,
							PTSDTSIndicator: astits.PTSDTSIndicatorOnlyPTS,
							PTS:             &astits.ClockReference{Base: pts},
						},
						StreamID: 224,
					},
					Data: enc,
				},
			})

			pts += frameDuration
		}
	}

	return buf.Bytes()
}

// BenchmarkMuxWriteH264 benchmarks the MPEG-TS muxer (writer side).
// Simulates what happens per SRT reader: take an H264 AU and mux it into MPEG-TS.
// Includes DTS extraction, matching the real production path in from_stream.go.
func BenchmarkMuxWriteH264(b *testing.B) {
	w := &mcmpegts.Writer{
		W:      io.Discard,
		Tracks: []*mcmpegts.Track{{Codec: &tscodecs.H264{}}},
	}
	_ = w.Initialize()

	idr := makeH264IDR(50_000)
	pframe := makeH264PFrame(5_000)

	var dtsExtractor *h264.DTSExtractor

	b.ResetTimer()
	b.ReportAllocs()

	pts := int64(0)
	for i := range b.N {
		var au [][]byte
		if i%30 == 0 {
			au = idr
		} else {
			au = pframe
		}

		// Mirror production: create the extractor once on the first IDR, never reset.
		if dtsExtractor == nil {
			dtsExtractor = &h264.DTSExtractor{}
			dtsExtractor.Initialize()
		}

		dts, err := dtsExtractor.Extract(au, pts)
		if err != nil {
			b.Fatal(err)
		}

		_ = w.WriteH264(w.Tracks[0], pts, dts, au)
		pts += 3000
	}
}

// BenchmarkDemuxReadH264 benchmarks the MPEG-TS demuxer (reader/ingest side).
// Pre-generates a TS stream once; each iteration creates a fresh EnhancedReader
// so that the reader's internal TS state (continuity counters, PAT/PMT tables)
// is clean. Initialization is excluded from the timed region.
func BenchmarkDemuxReadH264(b *testing.B) {
	tsData := generateTSData(5)

	b.ResetTimer()
	b.ReportAllocs()

	for range b.N {
		b.StopTimer()
		src := bytes.NewReader(tsData)
		r := &EnhancedReader{R: src}
		if err := r.Initialize(); err != nil {
			b.Fatal(err)
		}
		r.OnDataH264(r.Tracks()[0], func(_ int64, _ int64, _ [][]byte) error {
			return nil
		})
		b.StartTimer()

		for {
			err := r.Read()
			if err != nil {
				break
			}
		}
	}
}

// BenchmarkFromStream benchmarks the publisher-side cost of writing units into a
// stream that has one active SRT reader. WriteUnit enqueues work non-blocking;
// the reader goroutine performs DTS extraction, MPEG-TS muxing, and flushing
// concurrently. WriteQueueSize is set large enough to ensure no frames are
// dropped during the benchmark run.
func BenchmarkFromStream(b *testing.B) {
	desc := &description.Session{Medias: []*description.Media{{
		Type: description.MediaTypeVideo,
		Formats: []format.Format{&format.H264{
			PayloadTyp:        96,
			PacketizationMode: 1,
		}},
	}}}

	strm := &stream.Stream{
		Desc:              desc,
		WriteQueueSize:    1 << 20, // large enough to never drop frames during benchmark
		RTPMaxPayloadSize: 1450,
		ReplaceNTP:        true,
		Parent:            benchNilLogger{},
	}
	_ = strm.Initialize()
	defer strm.Close()

	bw := bufio.NewWriterSize(io.Discard, 1316) // same size as srtMaxPayloadSize

	r := &stream.Reader{Parent: benchNilLogger{}}
	err := FromStream(desc, r, bw, mockSRTConn{}, 10*time.Second)
	if err != nil {
		b.Fatal(err)
	}

	strm.AddReader(r)
	defer strm.RemoveReader(r)

	idr := makeH264IDR(50_000)
	pframe := makeH264PFrame(5_000)

	// drain reader errors in background
	go func() {
		<-r.Error()
	}()

	ss := &stream.SubStream{
		Stream: strm,
	}
	_ = ss.Initialize()

	media := desc.Medias[0]
	forma := media.Formats[0]

	b.ResetTimer()
	b.ReportAllocs()

	pts := int64(0)
	for i := range b.N {
		var au [][]byte
		if i%30 == 0 {
			au = idr
		} else {
			au = pframe
		}
		ss.WriteUnit(media, forma, &unit.Unit{
			PTS:     pts,
			Payload: unit.PayloadH264(au),
		})
		pts += 3000
	}
}

type benchNilLogger struct{}

func (benchNilLogger) Log(_ logger.Level, _ string, _ ...any) {}
