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
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/metric"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func TestEstimateTantivyValidityBitmapBytesWordAligned(t *testing.T) {
	require.EqualValues(t, 0, estimateTantivyValidityBitmapBytes(-1))
	require.EqualValues(t, 0, estimateTantivyValidityBitmapBytes(0))
	require.EqualValues(t, 8, estimateTantivyValidityBitmapBytes(1))
	require.EqualValues(t, 8, estimateTantivyValidityBitmapBytes(64))
	require.EqualValues(t, 16, estimateTantivyValidityBitmapBytes(65))
	require.EqualValues(t, 24, estimateTantivyValidityBitmapBytes(129))
}

func TestDaxFieldEstimatesPreserveHostMemoryAndRespectEligibility(t *testing.T) {
	for _, vector := range []bool{false, true} {
		for _, mmap := range []bool{false, true} {
			field := &schemapb.FieldSchema{FieldID: 100, Name: "value", DataType: schemapb.DataType_Int64}
			if vector {
				field.DataType = schemapb.DataType_FloatVector
				field.TypeParams = []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "4"}}
			}
			value := "false"
			if mmap {
				value = "true"
			}
			field.TypeParams = append(field.TypeParams, &commonpb.KeyValuePair{Key: common.MmapEnabledKey, Value: value})
			schema := &schemapb.CollectionSchema{Name: "dax_estimates", Fields: []*schemapb.FieldSchema{field}}
			info := &querypb.SegmentLoadInfo{NumOfRows: 16, BinlogPaths: []*datapb.FieldBinlog{
				{FieldID: 100, Binlogs: []*datapb.Binlog{{MemorySize: 256, LogSize: 128, EntriesNum: 16}}},
			}}
			final, err := EstimateSegmentFinalResource(context.Background(), schema, info,
				SegmentFinalEstimateOptions{DaxMmap: true, MmapVectorField: !mmap, MmapScalarField: !mmap}, nil)
			require.NoError(t, err)
			require.Zero(t, final.DiskBytes)
			if mmap {
				require.EqualValues(t, 256, final.DaxBytes)
				require.Zero(t, final.MemoryBytes)
			} else {
				require.Zero(t, final.DaxBytes)
				require.EqualValues(t, 256, final.MemoryBytes)
			}
			for _, tiered := range []bool{false, true} {
				t.Run(field.GetDataType().String()+"/mmap="+value+"/tiered="+strconv.FormatBool(tiered), func(t *testing.T) {
					options := SegmentLoadingEstimateOptions{
						MmapVectorField:       !mmap,
						MmapScalarField:       !mmap,
						TieredEvictionEnabled: tiered,
					}
					file, err := EstimateSegmentLoadingResource(context.Background(), schema, info, options, nil)
					require.NoError(t, err)
					options.DaxMmap = true
					dax, err := EstimateSegmentLoadingResource(context.Background(), schema, info, options, nil)
					require.NoError(t, err)

					require.Equal(t, file.MemoryBytes, dax.MemoryBytes)
					require.Equal(t, file.DiskBytes, dax.DaxBytes)
					require.Zero(t, file.DaxBytes)
					require.Zero(t, dax.DiskBytes)
					if tiered {
						require.Zero(t, dax.MemoryBytes)
						require.Zero(t, dax.DaxBytes)
					} else if mmap {
						require.Zero(t, dax.MemoryBytes)
						require.EqualValues(t, 256, dax.DaxBytes)
					} else {
						require.EqualValues(t, 256, dax.MemoryBytes)
						require.Zero(t, dax.DaxBytes)
					}
				})
			}
		}
	}
}

func TestEstimateSegmentFinalResourceUsesBinlogStatsAndTieredRatio(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Name: "test_final_estimate",
		Fields: []*schemapb.FieldSchema{
			{FieldID: common.TimeStampField, Name: common.TimeStampFieldName, DataType: schemapb.DataType_Int64},
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "vec", DataType: schemapb.DataType_FloatVector, TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "4"}}},
			{FieldID: 102, Name: "json", DataType: schemapb.DataType_JSON},
			{FieldID: 103, Name: "bm25", DataType: schemapb.DataType_SparseFloatVector},
		},
	}
	loadInfo := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    10,
		BinlogPaths: []*datapb.FieldBinlog{
			{
				FieldID: common.TimeStampField,
				Binlogs: []*datapb.Binlog{
					{MemorySize: 80, LogSize: 50, EntriesNum: 10},
				},
			},
			{
				FieldID: 101,
				Binlogs: []*datapb.Binlog{
					{LogSize: 160},
				},
			},
			{
				FieldID: 102,
				Binlogs: []*datapb.Binlog{
					{MemorySize: 200, LogSize: 120},
				},
			},
		},
		Statslogs: []*datapb.FieldBinlog{
			{Binlogs: []*datapb.Binlog{{MemorySize: 30, LogSize: 20}}},
		},
		Deltalogs: []*datapb.FieldBinlog{
			{Binlogs: []*datapb.Binlog{{MemorySize: 40, LogSize: 40}}},
		},
		Bm25Logs: []*datapb.FieldBinlog{
			{FieldID: 103, Binlogs: []*datapb.Binlog{{MemorySize: 40, LogSize: 20}}},
		},
		JsonKeyStatsLogs: map[int64]*datapb.JsonKeyStats{
			102: {MemorySize: 100, LogSize: 90},
		},
		TextStatsLogs: map[int64]*datapb.TextIndexStats{
			102: {MemorySize: 50, LogSize: 40},
		},
	}

	for _, test := range []struct {
		name           string
		tieredEnabled  bool
		expectedMemory uint64
		expectedDisk   uint64
	}{
		{name: "disabled uses full evictable resource", expectedMemory: 778, expectedDisk: 310},
		{name: "enabled applies cache ratios", tieredEnabled: true, expectedMemory: 484, expectedDisk: 78},
	} {
		t.Run(test.name, func(t *testing.T) {
			usage, err := EstimateSegmentFinalResource(context.Background(), schema, loadInfo, SegmentFinalEstimateOptions{
				MmapVectorField:                    true,
				MmapScalarField:                    false,
				MmapJSONStats:                      true,
				TieredEvictionEnabled:              test.tieredEnabled,
				TieredEvictableMemoryCacheRatio:    0.5,
				TieredEvictableDiskCacheRatio:      0.25,
				DeltaDataExpansionFactor:           2,
				JSONKeyStatsExpansionFactor:        1.5,
				TextIndexExpansionFactor:           2,
				PreferFieldDataWhenIndexHasRawData: false,
			}, nil)

			require.NoError(t, err)
			require.Equal(t, test.expectedMemory, usage.MemoryBytes)
			require.Equal(t, test.expectedDisk, usage.DiskBytes)
		})
	}
}

func TestEstimateSegmentLoadingResourceAccountsForTantivyValidityBitmap(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Name: "test_text_loading_estimate",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "text", DataType: schemapb.DataType_VarChar},
		},
	}
	loadInfo := &querypb.SegmentLoadInfo{
		NumOfRows: 65,
		TextStatsLogs: map[int64]*datapb.TextIndexStats{
			101: {FieldID: 101, MemorySize: 100},
		},
	}

	for _, test := range []struct {
		name           string
		mmap           bool
		tiered         bool
		expectedMemory uint64
		expectedDisk   uint64
	}{
		{name: "non-mmap", expectedMemory: 116},
		{name: "mmap", mmap: true, expectedMemory: 16, expectedDisk: 100},
		{name: "tiered skips loading reservation", tiered: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			usage, err := EstimateSegmentLoadingResource(context.Background(), schema, loadInfo, SegmentLoadingEstimateOptions{
				MmapScalarField:          test.mmap,
				TieredEvictionEnabled:    test.tiered,
				TextIndexExpansionFactor: 1,
			}, nil)

			require.NoError(t, err)
			require.Equal(t, test.expectedMemory, usage.MemoryBytes)
			require.Equal(t, test.expectedDisk, usage.DiskBytes)
		})
	}
}

func TestEstimateSegmentFinalResourceAllowsZeroTieredRatio(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Name: "test_zero_tiered_ratio",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "vec", DataType: schemapb.DataType_FloatVector, TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "4"}}},
		},
	}
	loadInfo := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    10,
		BinlogPaths: []*datapb.FieldBinlog{
			{
				FieldID: 100,
				Binlogs: []*datapb.Binlog{
					{MemorySize: 100, LogSize: 80},
				},
			},
			{
				FieldID: 101,
				Binlogs: []*datapb.Binlog{
					{MemorySize: 200, LogSize: 160},
				},
			},
		},
		Statslogs: []*datapb.FieldBinlog{
			{Binlogs: []*datapb.Binlog{{MemorySize: 30, LogSize: 20}}},
		},
	}

	usage, err := EstimateSegmentFinalResource(context.Background(), schema, loadInfo, SegmentFinalEstimateOptions{
		MmapVectorField:                 true,
		TieredEvictionEnabled:           true,
		TieredEvictableMemoryCacheRatio: 0,
		TieredEvictableDiskCacheRatio:   0,
	}, nil)

	require.NoError(t, err)
	require.EqualValues(t, 30, usage.MemoryBytes)
	require.Zero(t, usage.DiskBytes)
}

func TestEstimateSegmentFinalResourceOnlyExpandsLegacyDelta(t *testing.T) {
	schema := &schemapb.CollectionSchema{Name: "test_delta_estimate"}

	for _, test := range []struct {
		name           string
		memorySize     int64
		logSize        int64
		expectedMemory uint64
	}{
		{
			name:           "storage v3 summary has no disk size",
			memorySize:     100,
			expectedMemory: 100,
		},
		{
			name:           "legacy compressed size uses expansion",
			memorySize:     100,
			logSize:        100,
			expectedMemory: 300,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			usage, err := EstimateSegmentFinalResource(context.Background(), schema, &querypb.SegmentLoadInfo{
				Deltalogs: []*datapb.FieldBinlog{{
					Binlogs: []*datapb.Binlog{{MemorySize: test.memorySize, LogSize: test.logSize}},
				}},
			}, SegmentFinalEstimateOptions{DeltaDataExpansionFactor: 3}, nil)

			require.NoError(t, err)
			require.Equal(t, test.expectedMemory, usage.MemoryBytes)
			require.Zero(t, usage.DiskBytes)
		})
	}
}

func TestEstimateSegmentFinalResourceSkipsDroppedFields(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Name: "test_dropped_fields",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		},
	}

	t.Run("index", func(t *testing.T) {
		runnerCalled := false
		usage, err := EstimateSegmentFinalResource(context.Background(), schema, &querypb.SegmentLoadInfo{
			IndexInfos: []*querypb.FieldIndexInfo{
				{FieldID: 999, IndexFilePaths: []string{"index"}},
			},
			BinlogPaths: []*datapb.FieldBinlog{
				{FieldID: 100, Binlogs: []*datapb.Binlog{{MemorySize: 64}}},
			},
		}, SegmentFinalEstimateOptions{}, func(fn func() error) error {
			runnerCalled = true
			return fn()
		})

		require.NoError(t, err)
		require.False(t, runnerCalled)
		require.EqualValues(t, 64, usage.MemoryBytes)
		require.Zero(t, usage.DiskBytes)
	})

	t.Run("binlog group with only dropped fields", func(t *testing.T) {
		usage, err := EstimateSegmentFinalResource(context.Background(), schema, &querypb.SegmentLoadInfo{
			BinlogPaths: []*datapb.FieldBinlog{
				{
					FieldID:     200,
					ChildFields: []int64{999},
					Binlogs:     []*datapb.Binlog{{MemorySize: 128}},
				},
				{
					FieldID: 998,
					Binlogs: []*datapb.Binlog{{MemorySize: 128}},
				},
			},
		}, SegmentFinalEstimateOptions{}, nil)

		require.NoError(t, err)
		require.Zero(t, usage.MemoryBytes)
		require.Zero(t, usage.DiskBytes)
	})

	t.Run("binlog group with live and dropped fields", func(t *testing.T) {
		usage, err := EstimateSegmentFinalResource(context.Background(), schema, &querypb.SegmentLoadInfo{
			BinlogPaths: []*datapb.FieldBinlog{
				{
					FieldID:     200,
					ChildFields: []int64{999, 100},
					Binlogs:     []*datapb.Binlog{{MemorySize: 128}},
				},
			},
		}, SegmentFinalEstimateOptions{MmapVectorField: true}, nil)

		require.NoError(t, err)
		require.EqualValues(t, 128, usage.MemoryBytes)
		require.Zero(t, usage.DiskBytes)
	})
}

func TestEstimateSegmentLoadingResourceSkipsCAGRAGPUMemoryWhenAdaptForCPU(t *testing.T) {
	paramtable.Init()

	schema := &schemapb.CollectionSchema{
		Name: "test_gpu_adapt_for_cpu",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "vec", DataType: schemapb.DataType_FloatVector, TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "4"}}},
		},
	}
	loadInfo := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    10,
		IndexInfos: []*querypb.FieldIndexInfo{
			{
				FieldID:        101,
				IndexID:        10,
				BuildID:        11,
				IndexFilePaths: []string{"index"},
				IndexParams: []*commonpb.KeyValuePair{
					{Key: common.IndexTypeKey, Value: "GPU_CAGRA"},
					{Key: common.MetricTypeKey, Value: metric.L2},
					{Key: "adapt_for_cpu", Value: "true"},
				},
			},
		},
	}

	usage, err := EstimateSegmentLoadingResource(context.Background(), schema, loadInfo, SegmentLoadingEstimateOptions{}, func(func() error) error {
		return nil
	})

	require.NoError(t, err)
	require.Empty(t, usage.FieldGPUMemoryBytes)
}

func TestEstimateSegmentLoadingResourceKeepsMilvusTableRealPKEager(t *testing.T) {
	paramtable.Init()

	schema := &schemapb.CollectionSchema{
		Name:           "test_milvus_table_real_pk",
		ExternalSource: "s3://bucket/source",
		ExternalSpec:   `{"format":"milvus-table"}`,
		Fields: []*schemapb.FieldSchema{
			{
				FieldID:       100,
				Name:          "pk",
				DataType:      schemapb.DataType_Int64,
				IsPrimaryKey:  true,
				ExternalField: "pk",
				TypeParams: []*commonpb.KeyValuePair{
					{Key: common.WarmupKey, Value: common.WarmupDisable},
				},
			},
			{
				FieldID:       101,
				Name:          "vec",
				DataType:      schemapb.DataType_FloatVector,
				ExternalField: "vec",
				TypeParams: []*commonpb.KeyValuePair{
					{Key: common.DimKey, Value: "4"},
					{Key: common.WarmupKey, Value: common.WarmupDisable},
				},
			},
		},
	}
	loadInfo := &querypb.SegmentLoadInfo{
		CollectionID: 1,
		PartitionID:  2,
		SegmentID:    3,
		NumOfRows:    10,
		BinlogPaths: []*datapb.FieldBinlog{
			{
				FieldID:     0,
				ChildFields: []int64{100, 101},
				Binlogs: []*datapb.Binlog{
					{MemorySize: 1000, LogSize: 1000, EntriesNum: 10},
				},
			},
		},
	}

	usage, err := EstimateSegmentLoadingResource(context.Background(), schema, loadInfo, SegmentLoadingEstimateOptions{
		ExternalRawDataFactor: 2,
	}, nil)

	require.NoError(t, err)
	require.EqualValues(t, 2000, usage.MemoryBytes)
	require.Zero(t, usage.DiskBytes)
	require.EqualValues(t, 100, loadInfo.GetEstimatedBytesPerRow())
}

func TestDaxIndexEstimatesRemoveStagingDisk(t *testing.T) {
	field := &schemapb.FieldSchema{FieldID: 100, Name: "vec", DataType: schemapb.DataType_FloatVector,
		TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "16"}}}
	index := &querypb.FieldIndexInfo{FieldID: 100, IndexID: 10, BuildID: 11, IndexSize: 1048576, NumRows: 1000,
		IndexParams: []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: "HNSW"},
			{Key: common.MetricTypeKey, Value: "L2"}, {Key: common.MmapEnabledKey, Value: "true"}},
		IndexFilePaths: []string{"/unused/index"}}
	info := &querypb.SegmentLoadInfo{CollectionID: 1, PartitionID: 2, SegmentID: 3, NumOfRows: 1000,
		IndexInfos: []*querypb.FieldIndexInfo{index}}
	schema := &schemapb.CollectionSchema{Name: "dax_index", Fields: []*schemapb.FieldSchema{field}}
	fileFinal, err := EstimateSegmentFinalResource(context.Background(), schema, info, SegmentFinalEstimateOptions{}, nil)
	require.NoError(t, err)
	daxFinal, err := EstimateSegmentFinalResource(context.Background(), schema, info, SegmentFinalEstimateOptions{DaxMmap: true}, nil)
	require.NoError(t, err)
	require.NotZero(t, fileFinal.DiskBytes)
	require.Zero(t, daxFinal.DiskBytes)
	require.Equal(t, fileFinal.DiskBytes, daxFinal.DaxBytes)
	require.Equal(t, fileFinal.MemoryBytes, daxFinal.MemoryBytes)
	fileLoad, err := EstimateSegmentLoadingResource(context.Background(), schema, info, SegmentLoadingEstimateOptions{}, nil)
	require.NoError(t, err)
	daxLoad, err := EstimateSegmentLoadingResource(context.Background(), schema, info, SegmentLoadingEstimateOptions{DaxMmap: true}, nil)
	require.NoError(t, err)
	require.Zero(t, daxLoad.DiskBytes)
	require.Equal(t, fileLoad.DiskBytes, daxLoad.DaxBytes)
	require.Equal(t, fileLoad.MemoryBytes, daxLoad.MemoryBytes)
	index.IndexParams[2].Value = "false"
	disabled, err := EstimateSegmentFinalResource(context.Background(), schema, info, SegmentFinalEstimateOptions{DaxMmap: true}, nil)
	require.NoError(t, err)
	require.Zero(t, disabled.DaxBytes)
}

func TestDaxMinHashInternalMmapEstimates(t *testing.T) {
	for _, host := range []bool{false, true} {
		for _, raw := range []bool{false, true} {
			field := &schemapb.FieldSchema{FieldID: 100, Name: "vec", DataType: schemapb.DataType_BinaryVector,
				TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "2048"}}}
			index := &querypb.FieldIndexInfo{FieldID: 100, IndexID: 10, BuildID: 11, IndexSize: 1048576, NumRows: 128,
				IndexParams: []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: "MINHASH_LSH"},
					{Key: common.MetricTypeKey, Value: "MHJACCARD"}, {Key: common.MmapEnabledKey, Value: "false"},
					{Key: "mh_lsh_code_in_mem", Value: strconv.FormatBool(host)},
					{Key: "with_raw_data", Value: strconv.FormatBool(raw)}}, IndexFilePaths: []string{"/unused/index"}}
			info := &querypb.SegmentLoadInfo{CollectionID: 1, PartitionID: 2, SegmentID: 3, NumOfRows: 128,
				IndexInfos: []*querypb.FieldIndexInfo{index}}
			schema := &schemapb.CollectionSchema{Name: "minhash_dax", Fields: []*schemapb.FieldSchema{field}}
			require.False(t, isIndexMmapEnable(field, index))
			fileFinal, err := EstimateSegmentFinalResource(context.Background(), schema, info, SegmentFinalEstimateOptions{}, nil)
			require.NoError(t, err)
			daxFinal, err := EstimateSegmentFinalResource(context.Background(), schema, info, SegmentFinalEstimateOptions{DaxMmap: true}, nil)
			require.NoError(t, err)
			fileLoad, err := EstimateSegmentLoadingResource(context.Background(), schema, info, SegmentLoadingEstimateOptions{}, nil)
			require.NoError(t, err)
			daxLoad, err := EstimateSegmentLoadingResource(context.Background(), schema, info, SegmentLoadingEstimateOptions{DaxMmap: true}, nil)
			require.NoError(t, err)
			require.Equal(t, fileFinal.MemoryBytes, daxFinal.MemoryBytes)
			require.Equal(t, fileLoad.MemoryBytes, daxLoad.MemoryBytes)
			if !host || raw {
				require.Zero(t, daxFinal.DiskBytes)
				require.Zero(t, daxLoad.DiskBytes)
				require.Equal(t, fileFinal.DiskBytes, daxFinal.DaxBytes)
				require.Equal(t, fileLoad.DiskBytes, daxLoad.DaxBytes)
			} else {
				require.Equal(t, fileFinal, daxFinal)
				require.Equal(t, fileLoad, daxLoad)
			}
		}
	}
}

func TestDaxBitmapLoadingEstimateUsesNativePeak(t *testing.T) {
	paramtable.Init()
	field := &schemapb.FieldSchema{FieldID: 100, Name: "value", DataType: schemapb.DataType_Int64}
	index := &querypb.FieldIndexInfo{FieldID: 100, IndexSize: 1048576, NumRows: 1000,
		IndexParams: []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: "BITMAP"},
			{Key: common.MmapEnabledKey, Value: "true"}}, IndexFilePaths: []string{"/unused/index"}}
	info := &querypb.SegmentLoadInfo{NumOfRows: 1000, IndexInfos: []*querypb.FieldIndexInfo{index}}
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{field}}
	native, err := EstimateIndexLoadResource(context.Background(), field, info, index)
	require.NoError(t, err)
	require.EqualValues(t, index.GetIndexSize()*2, native.MaxDiskBytes)
	file, err := EstimateSegmentLoadingResource(context.Background(), schema, info, SegmentLoadingEstimateOptions{}, nil)
	require.NoError(t, err)
	dax, err := EstimateSegmentLoadingResource(context.Background(), schema, info, SegmentLoadingEstimateOptions{DaxMmap: true}, nil)
	require.NoError(t, err)
	require.Equal(t, native.MaxDiskBytes, file.DiskBytes)
	require.Equal(t, native.MaxDiskBytes, dax.DaxBytes)
	require.Zero(t, dax.DiskBytes)
	require.Equal(t, file.MemoryBytes, dax.MemoryBytes)
}

func TestDaxIndexEstimatesSeparateMmapIDArrays(t *testing.T) {
	paramtable.Init()
	params := paramtable.Get()
	const i2oKey = "knowhere.MINHASH_LSH.load.enable_mmap_i2o_map"
	const o2iKey = "knowhere.MINHASH_LSH.load.enable_mmap_o2i_map"
	defer params.Reset(i2oKey)
	defer params.Reset(o2iKey)
	for _, host := range []bool{true, false} {
		for _, maps := range []struct {
			name     string
			i2o, o2i bool
		}{
			{name: "disabled"},
			{name: "i2o", i2o: true},
			{name: "o2i", o2i: true},
			{name: "both", i2o: true, o2i: true},
		} {
			t.Run("host_hash="+strconv.FormatBool(host)+"/"+maps.name, func(t *testing.T) {
				require.NoError(t, params.Save(i2oKey, strconv.FormatBool(maps.i2o)))
				require.NoError(t, params.Save(o2iKey, strconv.FormatBool(maps.o2i)))
				field := &schemapb.FieldSchema{FieldID: 100, Name: "vec", DataType: schemapb.DataType_BinaryVector, Nullable: true,
					TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "2048"}}}
				index := &querypb.FieldIndexInfo{FieldID: 100, IndexSize: 1048576, NumRows: 256, CurrentIndexVersion: 8,
					IndexParams: []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: "MINHASH_LSH"},
						{Key: common.MetricTypeKey, Value: "MHJACCARD"}, {Key: common.MmapEnabledKey, Value: "false"},
						{Key: "mh_lsh_code_in_mem", Value: strconv.FormatBool(host)}, {Key: "with_raw_data", Value: "false"}},
					IndexFilePaths: []string{"/unused/index"}}
				info := &querypb.SegmentLoadInfo{NumOfRows: 256, IndexInfos: []*querypb.FieldIndexInfo{index}}
				schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{field}}
				withoutIDs := proto.Clone(index).(*querypb.FieldIndexInfo)
				withoutIDs.IndexParams = append(withoutIDs.IndexParams,
					&commonpb.KeyValuePair{Key: "enable_mmap_i2o_map", Value: "false"},
					&commonpb.KeyValuePair{Key: "enable_mmap_o2i_map", Value: "false"})
				baseline, err := EstimateIndexLoadResource(context.Background(), field, info, withoutIDs)
				require.NoError(t, err)
				require.Zero(t, baseline.MmapIDBytes)
				var idBytes uint64
				if maps.i2o || maps.o2i {
					idBytes = uint64(index.GetNumRows()) * 4
				}
				for _, dax := range []bool{false, true} {
					final, err := EstimateSegmentFinalResource(context.Background(), schema, info, SegmentFinalEstimateOptions{DaxMmap: dax}, nil)
					require.NoError(t, err)
					loading, err := EstimateSegmentLoadingResource(context.Background(), schema, info, SegmentLoadingEstimateOptions{DaxMmap: dax}, nil)
					require.NoError(t, err)
					finalDisk, loadingDisk := baseline.FinalDiskBytes+idBytes, baseline.MaxDiskBytes+idBytes
					var finalDax, loadingDax uint64
					if dax {
						if host {
							finalDisk, loadingDisk = baseline.FinalDiskBytes, baseline.MaxDiskBytes
							finalDax, loadingDax = idBytes, idBytes
						} else {
							finalDax, loadingDax = finalDisk, loadingDisk
							finalDisk, loadingDisk = 0, 0
						}
					}
					require.Equal(t, finalDisk, final.DiskBytes)
					require.Equal(t, finalDax, final.DaxBytes)
					require.Equal(t, loadingDisk, loading.DiskBytes)
					require.Equal(t, loadingDax, loading.DaxBytes)
					require.Equal(t, baseline.FinalMemoryBytes, final.MemoryBytes)
					require.Equal(t, baseline.MaxMemoryBytes, loading.MemoryBytes)
				}
				tiered, err := EstimateSegmentLoadingResource(context.Background(), schema, info,
					SegmentLoadingEstimateOptions{DaxMmap: true, TieredEvictionEnabled: true}, nil)
				require.NoError(t, err)
				require.Zero(t, tiered.DiskBytes)
				require.Zero(t, tiered.DaxBytes)
			})
		}
	}
}
