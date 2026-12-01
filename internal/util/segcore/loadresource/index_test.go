// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package loadresource

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func TestEstimateIndexLoadResourceDoesNotReadIndexFiles(t *testing.T) {
	field := &schemapb.FieldSchema{
		FieldID:  100,
		Name:     "vec",
		DataType: schemapb.DataType_FloatVector,
		TypeParams: []*commonpb.KeyValuePair{
			{Key: common.DimKey, Value: "128"},
		},
	}
	segment := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    1000,
	}
	index := &querypb.FieldIndexInfo{
		FieldID:   100,
		IndexID:   10,
		BuildID:   11,
		IndexSize: 1024 * 1024,
		NumRows:   1000,
		IndexParams: []*commonpb.KeyValuePair{
			{Key: common.IndexTypeKey, Value: "HNSW"},
			{Key: common.MetricTypeKey, Value: "L2"},
		},
		IndexFilePaths: []string{"/path/that/must/not/exist/index_file"},
	}

	usage, err := EstimateIndexLoadResource(context.Background(), field, segment, index)

	require.NoError(t, err)
	require.NotZero(t, usage.FinalMemoryBytes)
	require.True(t, usage.HasRawData)
}

func TestEstimateIndexLoadResourceWithRunner(t *testing.T) {
	field := &schemapb.FieldSchema{
		FieldID:  100,
		Name:     "vec",
		DataType: schemapb.DataType_FloatVector,
		TypeParams: []*commonpb.KeyValuePair{
			{Key: common.DimKey, Value: "128"},
		},
	}
	segment := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    1000,
	}
	index := &querypb.FieldIndexInfo{
		FieldID:   100,
		IndexID:   10,
		BuildID:   11,
		IndexSize: 1024 * 1024,
		NumRows:   1000,
		IndexParams: []*commonpb.KeyValuePair{
			{Key: common.IndexTypeKey, Value: "HNSW"},
			{Key: common.MetricTypeKey, Value: "L2"},
		},
	}
	calls := 0
	runner := func(fn func() error) error {
		calls++
		return fn()
	}

	usage, err := EstimateIndexLoadResourceWithRunner(context.Background(), field, segment, index, runner)

	require.NoError(t, err)
	require.NotZero(t, usage.FinalMemoryBytes)
	require.Equal(t, 1, calls)
}

func TestBuildCLoadIndexInfoPreservesIndexNumRows(t *testing.T) {
	field := &schemapb.FieldSchema{
		FieldID:  100,
		Name:     "vec",
		DataType: schemapb.DataType_FloatVector,
		TypeParams: []*commonpb.KeyValuePair{
			{Key: common.DimKey, Value: "128"},
		},
	}
	segment := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    1000,
	}
	index := &querypb.FieldIndexInfo{
		FieldID:   100,
		IndexID:   10,
		BuildID:   11,
		IndexSize: 1024 * 1024,
		IndexParams: []*commonpb.KeyValuePair{
			{Key: common.IndexTypeKey, Value: "HNSW"},
			{Key: common.MetricTypeKey, Value: "L2"},
		},
	}

	info, err := buildCLoadIndexInfo(field, segment, index)

	require.NoError(t, err)
	require.Zero(t, info.GetNumRows())
}

func TestBuildCLoadIndexInfoPreservesIndexStorePathVersion(t *testing.T) {
	field := &schemapb.FieldSchema{
		FieldID:  100,
		Name:     "vec",
		DataType: schemapb.DataType_FloatVector,
		TypeParams: []*commonpb.KeyValuePair{
			{Key: common.DimKey, Value: "128"},
		},
	}
	segment := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    1000,
	}
	index := &querypb.FieldIndexInfo{
		FieldID:               100,
		IndexID:               10,
		BuildID:               11,
		IndexSize:             1024 * 1024,
		IndexStorePathVersion: indexpb.IndexStorePathVersion_INDEX_STORE_PATH_VERSION_COLLECTION_ROOTED,
		IndexParams: []*commonpb.KeyValuePair{
			{Key: common.IndexTypeKey, Value: "HNSW"},
			{Key: common.MetricTypeKey, Value: "L2"},
		},
	}

	info, err := buildCLoadIndexInfo(field, segment, index)

	require.NoError(t, err)
	require.Equal(t, indexpb.IndexStorePathVersion_INDEX_STORE_PATH_VERSION_COLLECTION_ROOTED, info.GetIndexStorePathVersion())
}

func TestBuildCLoadIndexInfoResolvesMmap(t *testing.T) {
	paramtable.Init()

	t.Run("explicit disable takes precedence", func(t *testing.T) {
		paramtable.Get().Save(paramtable.Get().QueryNodeCfg.MmapVectorIndex.Key, "true")
		defer paramtable.Get().Reset(paramtable.Get().QueryNodeCfg.MmapVectorIndex.Key)

		info, err := buildCLoadIndexInfo(
			&schemapb.FieldSchema{DataType: schemapb.DataType_FloatVector},
			&querypb.SegmentLoadInfo{},
			&querypb.FieldIndexInfo{IndexParams: []*commonpb.KeyValuePair{
				{Key: common.IndexTypeKey, Value: "IVF_FLAT"},
				{Key: common.MmapEnabledKey, Value: "false"},
			}},
		)

		require.NoError(t, err)
		require.False(t, info.GetEnableMmap())
	})

	t.Run("global defaults apply to supported indexes", func(t *testing.T) {
		paramtable.Get().Save(paramtable.Get().QueryNodeCfg.MmapScalarIndex.Key, "true")
		defer paramtable.Get().Reset(paramtable.Get().QueryNodeCfg.MmapScalarIndex.Key)

		info, err := buildCLoadIndexInfo(
			&schemapb.FieldSchema{DataType: schemapb.DataType_String},
			&querypb.SegmentLoadInfo{},
			&querypb.FieldIndexInfo{IndexParams: []*commonpb.KeyValuePair{
				{Key: common.IndexTypeKey, Value: "INVERTED"},
			}},
		)

		require.NoError(t, err)
		require.True(t, info.GetEnableMmap())
	})
}

func TestBuildCLoadIndexInfoResolvesWarmup(t *testing.T) {
	paramtable.Init()
	paramtable.Get().Save(paramtable.Get().QueryNodeCfg.TieredWarmupScalarIndex.Key, common.WarmupAsync)
	defer paramtable.Get().Reset(paramtable.Get().QueryNodeCfg.TieredWarmupScalarIndex.Key)

	t.Run("index setting takes precedence", func(t *testing.T) {
		info, err := buildCLoadIndexInfo(
			&schemapb.FieldSchema{DataType: schemapb.DataType_String},
			&querypb.SegmentLoadInfo{},
			&querypb.FieldIndexInfo{IndexParams: []*commonpb.KeyValuePair{
				{Key: common.IndexTypeKey, Value: "INVERTED"},
				{Key: common.WarmupKey, Value: common.WarmupDisable},
			}},
		)

		require.NoError(t, err)
		require.Equal(t, common.WarmupDisable, info.GetIndexParams()[common.WarmupKey])
	})

	t.Run("global setting is the fallback", func(t *testing.T) {
		info, err := buildCLoadIndexInfo(
			&schemapb.FieldSchema{DataType: schemapb.DataType_String},
			&querypb.SegmentLoadInfo{},
			&querypb.FieldIndexInfo{IndexParams: []*commonpb.KeyValuePair{
				{Key: common.IndexTypeKey, Value: "INVERTED"},
			}},
		)

		require.NoError(t, err)
		require.Equal(t, common.WarmupAsync, info.GetIndexParams()[common.WarmupKey])
	})
}

func TestEstimateIndexLoadResourceReturnsErrorWithoutIndexType(t *testing.T) {
	field := &schemapb.FieldSchema{
		FieldID:  100,
		Name:     "vec",
		DataType: schemapb.DataType_FloatVector,
		TypeParams: []*commonpb.KeyValuePair{
			{Key: common.DimKey, Value: "128"},
		},
	}
	segment := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    1000,
	}
	index := &querypb.FieldIndexInfo{
		FieldID:   100,
		IndexID:   10,
		BuildID:   11,
		IndexSize: 1024 * 1024,
		NumRows:   1000,
	}

	usage, err := EstimateIndexLoadResource(context.Background(), field, segment, index)

	require.Error(t, err)
	require.Zero(t, usage)
}

func TestMinHashEstimateUsesEffectiveLoadDefaults(t *testing.T) {
	params := paramtable.Get()
	const key = "knowhere.MINHASH_LSH.load.mh_lsh_code_in_mem"
	require.NoError(t, params.Save(key, "false"))
	defer params.Reset(key)
	field := &schemapb.FieldSchema{FieldID: 100, DataType: schemapb.DataType_BinaryVector,
		TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "2048"}}}
	segment := &querypb.SegmentLoadInfo{NumOfRows: 128}
	index := &querypb.FieldIndexInfo{FieldID: 100, IndexSize: 1048576, NumRows: 128,
		IndexParams: []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: "MINHASH_LSH"},
			{Key: common.MetricTypeKey, Value: "MHJACCARD"}}}
	usage, err := EstimateIndexLoadResource(context.Background(), field, segment, index)
	require.NoError(t, err)
	require.True(t, usage.HasInternalMmap)
	index.IndexParams = append(index.IndexParams, &commonpb.KeyValuePair{Key: "mh_lsh_code_in_mem", Value: "true"})
	usage, err = EstimateIndexLoadResource(context.Background(), field, segment, index)
	require.NoError(t, err)
	require.False(t, usage.HasInternalMmap)
}

func TestMmapIDEstimateOnlyIncludesDiskLoadedVectors(t *testing.T) {
	paramtable.Init()
	for _, test := range []struct {
		indexType string
		dataType  schemapb.DataType
	}{
		{"HNSW", schemapb.DataType_FloatVector},
		{"INVERTED", schemapb.DataType_Int64},
	} {
		t.Run(test.indexType, func(t *testing.T) {
			field := &schemapb.FieldSchema{FieldID: 100, DataType: test.dataType, Nullable: true,
				TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "16"}}}
			index := &querypb.FieldIndexInfo{FieldID: 100, IndexSize: 1048576, NumRows: 256,
				IndexParams: []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: test.indexType},
					{Key: common.MetricTypeKey, Value: "L2"}, {Key: common.MmapEnabledKey, Value: "false"},
					{Key: "enable_mmap_i2o_map", Value: "true"}, {Key: "enable_mmap_o2i_map", Value: "true"}},
				IndexFilePaths: []string{"/unused/index"}}
			info := &querypb.SegmentLoadInfo{NumOfRows: 256, IndexInfos: []*querypb.FieldIndexInfo{index}}
			usage, err := EstimateIndexLoadResource(context.Background(), field, info, index)
			require.NoError(t, err)
			require.Zero(t, usage.MmapIDBytes)
			final, err := EstimateSegmentFinalResource(context.Background(),
				&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{field}}, info,
				SegmentFinalEstimateOptions{DaxMmap: true}, nil)
			require.NoError(t, err)
			require.Equal(t, usage.FinalDiskBytes, final.DiskBytes)
			require.Zero(t, final.DaxBytes)
		})
	}
}
