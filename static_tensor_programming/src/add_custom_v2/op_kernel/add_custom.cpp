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
        uint32_t xAddr = 0;
        uint32_t yAddr = xAddr + tileLength * sizeof(DTYPE_X);
        uint32_t zAddr = yAddr + tileLength * sizeof(DTYPE_Y);

        LocalTensor<DTYPE_X> xLocal(TPosition::VECIN, xAddr, tileLength);
        LocalTensor<DTYPE_Y> yLocal(TPosition::VECIN, yAddr, tileLength);
        LocalTensor<DTYPE_Z> zLocal(TPosition::VECOUT, zAddr, tileLength);

        /**
         * 单缓冲优化实现：
         * 在循环之前SetFlag，在循环之后WaitFlag，简化循环内部的分支判断。
         */
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        for (uint32_t i = 0; i < tileNum; i++) {
            // 迭代间依赖，确保上一轮计算完成后才进行本轮数据载入
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            DataCopy(xLocal, xGm[i * tileLength], tileLength);
            DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 迭代内依赖，确保数据载入完成后才进行计算
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // 迭代间依赖，确保上一轮结果写回完成后才进行本轮计算
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

            Add(zLocal, xLocal, yLocal, tileLength);

            // 迭代间依赖，确保本轮计算完成后才进行下一轮数据载入
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

            // 迭代内依赖，确保计算完成后才进行结果写回
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 迭代间依赖，确保本轮结果写回完成后才进行下一轮计算
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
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