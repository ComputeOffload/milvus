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

package initcore

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/util/pathutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestMmapBackendCgoInitialization(t *testing.T) {
	if os.Getenv("MILVUS_DAX_P1_TEST_CHILD") != "1" {
		cmd := exec.Command(os.Args[0], "-test.run=^TestMmapBackendCgoInitialization$", "-test.v")
		cmd.Env = append(os.Environ(), "MILVUS_DAX_P1_TEST_CHILD=1", "LOCALSTORAGE_PATH="+t.TempDir())
		output, err := cmd.CombinedOutput()
		require.NoError(t, err, "%s", output)
		return
	}
	paramtable.Init()
	params := paramtable.Get()
	cfg := &params.QueryNodeCfg
	missingDeviceCode := merr.CodeFileOpenFailed
	if runtime.GOOS != "linux" {
		missingDeviceCode = merr.CodeNotImplemented
	}
	for _, tc := range []struct {
		backend, path, message string
		code                   merr.SegcoreCode
	}{
		{"invalid", "", "must be file or dax", merr.CodeConfigInvalid},
		{"file\x00dax", "", "NUL bytes", merr.CodeConfigInvalid},
		{"", "", "must be file or dax", merr.CodeConfigInvalid},
		{"dax", "", "absolute device-DAX path", merr.CodeConfigInvalid},
		{"dax", "relative/dax1.0", "absolute device-DAX path", merr.CodeConfigInvalid},
		{"dax", "/dev/dax1.0\x00ignored", "NUL bytes", merr.CodeConfigInvalid},
		{"dax", filepath.Join(t.TempDir(), "absent-device"), "DAX", missingDeviceCode},
	} {
		require.NoError(t, params.Save(cfg.MmapBackend.Key, tc.backend))
		require.NoError(t, params.Save(cfg.MmapDaxPath.Key, tc.path))
		err := InitMmapManager(params, 123)
		require.ErrorContains(t, err, tc.message)
		require.Equal(t, int32(tc.code), merr.Status(err).GetCode())
		require.Equal(t, merr.SystemError, merr.GetErrorType(err))
		_, statErr := os.Stat(pathutil.GetPath(pathutil.GrowingMMapPath, 123))
		require.True(t, os.IsNotExist(statErr))
	}

	require.NoError(t, InitLocalChunkManager(params.LocalStorageCfg.Path.GetValue()))
	require.NoError(t, params.Save(cfg.MmapBackend.Key, "file"))
	require.NoError(t, params.Save(cfg.MmapDaxPath.Key, "ignored-by-file"))
	require.NoError(t, InitMmapManager(params, 123))
	marker := filepath.Join(pathutil.GetPath(pathutil.GrowingMMapPath, 123), "keep-on-reinit")
	require.NoError(t, os.WriteFile(marker, []byte("keep"), 0o600))
	require.NoError(t, InitMmapManager(params, 123))
	require.FileExists(t, marker)

	require.NoError(t, params.Save(cfg.MmapBackend.Key, "dax"))
	require.NoError(t, params.Save(cfg.MmapDaxPath.Key, "/dev/dax1.0"))
	err := InitMmapManager(params, 123)
	require.Error(t, err)
	require.FileExists(t, marker)
}

// Requires an exclusive scratch DAX device.
func TestMmapBackendRealDeviceInitialization(t *testing.T) {
	device := os.Getenv("MILVUS_TEST_DAX_DEVICE")
	if runtime.GOOS != "linux" || device == "" {
		t.Skip("requires Linux and MILVUS_TEST_DAX_DEVICE for an exclusive device")
	}
	if os.Getenv("MILVUS_DAX_P2_TEST_CHILD") != "1" {
		cmd := exec.Command(os.Args[0], "-test.run=^TestMmapBackendRealDeviceInitialization$", "-test.v")
		cmd.Env = append(os.Environ(), "MILVUS_DAX_P2_TEST_CHILD=1", "LOCALSTORAGE_PATH="+t.TempDir())
		output, err := cmd.CombinedOutput()
		require.NoError(t, err, "%s", output)
		return
	}
	paramtable.Init()
	params := paramtable.Get()
	require.NoError(t, params.Save(params.QueryNodeCfg.MmapBackend.Key, "dax"))
	require.NoError(t, params.Save(params.QueryNodeCfg.MmapDaxPath.Key, device))
	for range 2 {
		require.NoError(t, InitMmapManager(params, 456))
		_, statErr := os.Stat(pathutil.GetPath(pathutil.GrowingMMapPath, 456))
		require.True(t, os.IsNotExist(statErr))
	}
	require.NoError(t, params.Save(params.QueryNodeCfg.MmapBackend.Key, "file"))
	require.ErrorContains(t, InitMmapManager(params, 456), "cannot change")
}

func TestInitQueryNodeSharedResult(t *testing.T) {
	paramtable.Init()
	oldRole := paramtable.GetRole()
	t.Cleanup(func() { paramtable.SetRole(oldRole) })
	for _, role := range []string{typeutil.QueryNodeRole, typeutil.StreamingNodeRole, typeutil.StandaloneRole} {
		for _, fail := range []bool{false, true} {
			name := role + "/success"
			var want error
			if fail {
				name = role + "/failure"
				want = merr.SegcoreError(int32(merr.CodeNotImplemented), "DAX provider unavailable")
			}
			t.Run(name, func(t *testing.T) {
				paramtable.SetRole(role)
				initQueryNodeOnce = sync.Once{}
				initQueryNodeErr = nil
				t.Cleanup(func() {
					initQueryNodeOnce = sync.Once{}
					initQueryNodeErr = nil
				})
				var calls atomic.Int32
				entered, release := make(chan struct{}), make(chan struct{})
				patch := mockey.Mock(doInitQueryNodeOnce).To(func(context.Context) error {
					calls.Add(1)
					close(entered)
					<-release
					return want
				}).Build()
				defer patch.UnPatch()
				results := make([]error, 32)
				var wg sync.WaitGroup
				for i := range results {
					wg.Add(1)
					go func(i int) {
						defer wg.Done()
						results[i] = InitQueryNode(context.Background())
					}(i)
				}
				<-entered
				close(release)
				wg.Wait()
				for _, got := range results {
					require.Equal(t, want, got)
				}
				require.Equal(t, want, InitQueryNode(context.Background()))
				require.EqualValues(t, 1, calls.Load())
			})
		}
	}
}
