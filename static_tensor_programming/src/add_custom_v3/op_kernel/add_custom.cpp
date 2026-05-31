#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"
#include "kernel_operator_dump_tensor_intf_impl.h"

using namespace AscendC;

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() = default;
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = blockLength / tileNum;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + blockLength * GetBlockIdx(), blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + blockLength * GetBlockIdx(), blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z*)z + blockLength * GetBlockIdx(), blockLength);
    }
    __aicore__ inline void Process()
    {
        uint32_t xAddrPing = 0;
        uint32_t yAddrPing = xAddrPing + tileLength * sizeof(DTYPE_X);
        uint32_t zAddrPing = yAddrPing + tileLength * sizeof(DTYPE_Y);
        uint32_t xAddrPong = zAddrPing + tileLength * sizeof(DTYPE_Z);
        uint32_t yAddrPong = xAddrPong + tileLength * sizeof(DTYPE_X);
        uint32_t zAddrPong = yAddrPong + tileLength * sizeof(DTYPE_Y);

        LocalTensor<DTYPE_X> xLocalPing(TPosition::VECIN, xAddrPing, tileLength);
        LocalTensor<DTYPE_Y> yLocalPing(TPosition::VECIN, yAddrPing, tileLength);
        LocalTensor<DTYPE_Z> zLocalPing(TPosition::VECOUT, zAddrPing, tileLength);
        LocalTensor<DTYPE_X> xLocalPong(TPosition::VECIN, xAddrPong, tileLength);
        LocalTensor<DTYPE_Y> yLocalPong(TPosition::VECIN, yAddrPong, tileLength);
        LocalTensor<DTYPE_Z> zLocalPong(TPosition::VECOUT, zAddrPong, tileLength);

        // 双缓冲实现
        for (uint32_t i = 0; i < tileNum / 2; i++) {
            /***** Ping *****/
            // 迭代间依赖，确保上一轮Ping计算完成后才进行本轮Ping数据载入
            if (i != 0) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }

            DataCopy(xLocalPing, xGm[i * 2 * tileLength], tileLength);
            DataCopy(yLocalPing, yGm[i * 2 * tileLength], tileLength);

            // 迭代内依赖，确保Ping数据载入完成后才进行Ping计算
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // 迭代间依赖，确保上一轮Ping结果写回完成后才进行本轮Ping计算
            if (i != 0) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }

            Add(zLocalPing, xLocalPing, yLocalPing, tileLength);

            // 迭代间依赖，确保本轮Ping计算完成后才进行下一轮Ping数据载入
            if (i != tileNum / 2 - 1) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }

            // 迭代内依赖，确保Ping计算完成后才进行Ping结果写回
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            DataCopy(zGm[i * 2 * tileLength], zLocalPing, tileLength);

            // 迭代间依赖，确保本轮Ping结果写回完成后才进行下一轮Ping计算
            if (i != tileNum / 2 - 1) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }

            /***** Pong *****/
            // 迭代间依赖，确保上一轮Pong计算完成后才进行本轮Pong数据载入
            if (i != 0) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }

            DataCopy(xLocalPong, xGm[(i * 2 + 1) * tileLength], tileLength);
            DataCopy(yLocalPong, yGm[(i * 2 + 1) * tileLength], tileLength);

            // 迭代内依赖，确保Pong数据载入完成后才进行Pong计算
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

            // 迭代间依赖，确保上一轮Pong结果写回完成后才进行本轮Pong计算
            if (i != 0) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }

            Add(zLocalPong, xLocalPong, yLocalPong, tileLength);

            // 迭代间依赖，确保本轮Pong计算完成后才进行下一轮Pong数据载入
            if (i != tileNum / 2 - 1) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }

            // 迭代内依赖，确保Pong计算完成后才进行Pong结果写回
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);

            DataCopy(zGm[(i * 2 + 1) * tileLength], zLocalPong, tileLength);

            // 迭代间依赖，确保本轮Pong结果写回完成后才进行下一轮Pong计算
            if (i != tileNum / 2 - 1) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }

        /* 当tileNum为奇数时，还需处理最后一个tile */
        if (tileNum % 2 != 0) {
            // 确保上一轮计算完成后才进行本轮数据载入
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            DataCopy(xLocalPing, xGm[(tileNum - 1) * tileLength], tileLength);
            DataCopy(yLocalPing, yGm[(tileNum - 1) * tileLength], tileLength);

            // 确保本轮数据载入完成后才进行计算
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // 确保上一轮结果写回完成后才进行计算
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

            Add(zLocalPing, xLocalPing, yLocalPing, tileLength);

            // 确保计算完成后才进行结果写回
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            DataCopy(zGm[(tileNum - 1) * tileLength], zLocalPing, tileLength);
        }
    }

private:
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength, tileNum, tileLength;
};

__global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddCustomTilingData, tiling_data, tiling);
    KernelAddCustom op;
    op.Init(x, y, z, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}