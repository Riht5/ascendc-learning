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
        /**
         * 使用LocalMemAllocator，进行线性内存分配；
         * 在Bank Conflict不敏感场景下，可使用此种方式简化代码编写。
         */
        LocalMemAllocator<Hardware::UB> ubAllocator;
        LocalTensor<DTYPE_X> xLocalPing = ubAllocator.Alloc<TPosition::VECIN, DTYPE_X>(tileLength);
        LocalTensor<DTYPE_Y> yLocalPing = ubAllocator.Alloc<TPosition::VECIN, DTYPE_Y>(tileLength);
        LocalTensor<DTYPE_Z> zLocalPing = ubAllocator.Alloc<TPosition::VECOUT, DTYPE_Z>(tileLength);
        LocalTensor<DTYPE_X> xLocalPong = ubAllocator.Alloc<TPosition::VECIN, DTYPE_X>(tileLength);
        LocalTensor<DTYPE_Y> yLocalPong = ubAllocator.Alloc<TPosition::VECIN, DTYPE_Y>(tileLength);
        LocalTensor<DTYPE_Z> zLocalPong = ubAllocator.Alloc<TPosition::VECOUT, DTYPE_Z>(tileLength);

        /**
         * 优化双缓冲实现的迭代间同步机制，改用MTE2等待MTE3结束；
         * 之前MT2等待V、V等待MT3，代码逻辑复杂；
         * 由于实现了双缓冲，PingPong交替运行，因此更改后算子的性能影响不大。
         */
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        for (uint32_t i = 0; i < tileNum; i++) {
            auto eventID = (i % 2 == 0) ? EVENT_ID0 : EVENT_ID1;
            auto& xLocal = (i % 2 == 0) ? xLocalPing : xLocalPong;
            auto& yLocal = (i % 2 == 0) ? yLocalPing : yLocalPong;
            auto& zLocal = (i % 2 == 0) ? zLocalPing : zLocalPong;

            // 迭代间同步，确保上一轮结果写回完成后才进行本轮数据载入
            WaitFlag<HardEvent::MTE3_MTE2>(eventID);

            DataCopy(xLocal, xGm[i * tileLength], tileLength);
            DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 迭代内同步，确保本轮数据载入完成后才进行计算
            SetFlag<HardEvent::MTE2_V>(eventID);
            WaitFlag<HardEvent::MTE2_V>(eventID);

            Add(zLocal, xLocal, yLocal, tileLength);

            // 迭代内同步，确保本轮计算完成后才进行结果写回
            SetFlag<HardEvent::V_MTE3>(eventID);
            WaitFlag<HardEvent::V_MTE3>(eventID);

            DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 迭代间同步，确保本轮结果写回完成后才进行下一轮数据载入
            SetFlag<HardEvent::MTE3_MTE2>(eventID);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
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