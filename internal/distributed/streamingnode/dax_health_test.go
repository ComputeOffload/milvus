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

package streamingnode

import (
	"context"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/util/componentutil"
	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestDaxSharedHealthReporting(t *testing.T) {
	service := componentutil.NewComponentStateService(typeutil.StreamingNodeRole)
	server := &Server{componentState: service}
	service.OnInitialized(42)
	patch := mockey.Mock(initcore.CheckMmapHealth).Return(merr.SegcoreError(int32(merr.CodeMmapError), "unavailable")).Build()
	defer patch.UnPatch()
	require.Equal(t, commonpb.StateCode_Abnormal, server.Health(context.Background()))
	result, err := server.GetComponentStates(context.Background(), nil)
	require.NoError(t, err)
	require.EqualValues(t, 42, result.State.NodeID)
	require.Equal(t, commonpb.StateCode_Abnormal, result.State.StateCode)
	service.OnStopping()
	require.Equal(t, commonpb.StateCode_Stopping, server.Health(context.Background()))
}
