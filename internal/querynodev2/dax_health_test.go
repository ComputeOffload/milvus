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

package querynodev2

import (
	"context"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func TestDaxUnavailableRejectsRequestsButAllowsCleanup(t *testing.T) {
	paramtable.Init()
	node := NewQueryNode(context.Background(), nil)
	defer node.cancel()
	node.UpdateStateCode(commonpb.StateCode_Healthy)
	want := merr.SegcoreError(int32(merr.CodeMmapError), "DAX provider unavailable")
	patch := mockey.Mock(initcore.CheckMmapHealth).Return(want).Build()
	defer patch.UnPatch()
	ctx := context.Background()
	states, err := node.GetComponentStates(ctx, nil)
	require.NoError(t, err)
	require.Equal(t, commonpb.StateCode_Abnormal, states.State.StateCode)
	status, err := node.LoadSegments(ctx, &querypb.LoadSegmentsRequest{Infos: []*querypb.SegmentLoadInfo{{SegmentID: 1}}})
	require.NoError(t, err)
	require.Equal(t, merr.Code(want), status.GetCode())
	require.True(t, status.GetRetriable())
	search, err := node.Search(ctx, nil)
	require.NoError(t, err)
	require.Equal(t, merr.Code(want), search.Status.GetCode())
	query, err := node.Query(ctx, nil)
	require.NoError(t, err)
	require.Equal(t, merr.Code(want), query.Status.GetCode())
	require.NoError(t, node.lifetime.Add(merr.IsHealthyOrStopping))
	node.lifetime.Done()
	done := make(chan struct{})
	go func() { node.lifetime.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("rejected DAX request leaked a lifetime reference")
	}
}
