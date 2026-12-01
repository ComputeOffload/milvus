package segments

import (
	"context"
	"sync/atomic"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/metautil"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func publicationSegment(t *testing.T, id, version int64) *MockSegment {
	s := NewMockSegment(t)
	s.EXPECT().ID().Return(id).Maybe()
	s.EXPECT().Version().Return(version).Maybe()
	s.EXPECT().Shard().Return(metautil.Channel{}).Maybe()
	s.EXPECT().Collection().Return(int64(1)).Maybe()
	s.EXPECT().Type().Return(SegmentTypeSealed).Maybe()
	s.EXPECT().Level().Return(datapb.SegmentLevel_L1).Maybe()
	return s
}

func TestSegmentPublicationRejectsWithoutConsumingOwners(t *testing.T) {
	paramtable.Init()
	mgr := NewSegmentManager()
	old := publicationSegment(t, 1, 1)
	require.NoError(t, mgr.Put(context.Background(), SegmentTypeSealed, old))
	next := publicationSegment(t, 1, 2)
	other := publicationSegment(t, 2, 1)
	fault := merr.SegcoreError(2036, "test DAX unavailable")
	patch := mockey.Mock(initcore.AcquireMmapPublication).To(func() (func(), error) {
		return nil, fault
	}).Build()
	defer patch.UnPatch()
	err := mgr.Put(context.Background(), SegmentTypeSealed, next, other)
	require.ErrorIs(t, err, fault)
	require.Equal(t, int32(2036), merr.Code(err))
	require.Same(t, old, mgr.GetSealed(1))
	require.Nil(t, mgr.GetSealed(2))
	require.Equal(t, 1, mgr.CountBy())
	old.AssertNotCalled(t, "Release", mock.Anything)
	next.AssertNotCalled(t, "Release", mock.Anything)
	other.AssertNotCalled(t, "Release", mock.Anything)
}

func TestSegmentPublicationReleasesRedundantOutsideLease(t *testing.T) {
	paramtable.Init()
	mgr := NewSegmentManager()
	old := publicationSegment(t, 1, 2)
	require.NoError(t, mgr.Put(context.Background(), SegmentTypeSealed, old))
	redundant := publicationSegment(t, 1, 1)
	var held atomic.Bool
	patch := mockey.Mock(initcore.AcquireMmapPublication).To(func() (func(), error) {
		require.False(t, held.Swap(true))
		return func() { require.True(t, held.Swap(false)) }, nil
	}).Build()
	defer patch.UnPatch()
	redundant.On("Release", mock.Anything).Run(func(mock.Arguments) {
		require.False(t, held.Load())
		require.NoError(t, initcore.CheckMmapHealth())
	}).Return().Once()
	require.NoError(t, mgr.Put(context.Background(), SegmentTypeSealed, redundant))
	require.False(t, held.Load())
	require.Same(t, old, mgr.GetSealed(1))
}
