#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"
#include "kernel_operator_dump_tensor_intf_impl.h"

using namespace AscendC;

constexpr uint32_t DST_START_ADDR = 0x20000;
constexpr uint32_t ADDR_OFFSET = 0x100;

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
         * Bank Conflict：
         * a) RR冲突：多个读请求在同一bank group；
         * b) RW冲突：多个读写请求在同一bank。
         *
         * V4的问题：
         * a) x与y的读请求存在RR冲突；
         * b) z的写请求与x、y的读请求存在RW冲突。
         *
         * V5的优化：
         * a) 通过调整地址分配，使x与y的读请求分布在不同bank group，消除RR冲突；
         * b) 通过调整地址分配，使z的写请求分布在与x、y的读请求不同的bank，消除RW冲突。
         */
        uint32_t xAddrPing = 0;
        uint32_t yAddrPing = xAddrPing + tileLength * sizeof(DTYPE_X) + ADDR_OFFSET;
        uint32_t zAddrPing = DST_START_ADDR;
        uint32_t xAddrPong = yAddrPing + tileLength * sizeof(DTYPE_Y);
        uint32_t yAddrPong = xAddrPong + tileLength * sizeof(DTYPE_X) + ADDR_OFFSET;
        uint32_t zAddrPong = zAddrPing + tileLength * sizeof(DTYPE_Z);

        LocalTensor<DTYPE_X> xLocalPing(TPosition::VECIN, xAddrPing, tileLength);
        LocalTensor<DTYPE_Y> yLocalPing(TPosition::VECIN, yAddrPing, tileLength);
        LocalTensor<DTYPE_Z> zLocalPing(TPosition::VECOUT, zAddrPing, tileLength);
        LocalTensor<DTYPE_X> xLocalPong(TPosition::VECIN, xAddrPong, tileLength);
        LocalTensor<DTYPE_Y> yLocalPong(TPosition::VECIN, yAddrPong, tileLength);
        LocalTensor<DTYPE_Z> zLocalPong(TPosition::VECOUT, zAddrPong, tileLength);

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        for (uint32_t i = 0; i < tileNum; i++) {
            auto eventID = (i % 2 == 0) ? EVENT_ID0 : EVENT_ID1;
            auto& xLocal = (i % 2 == 0) ? xLocalPing : xLocalPong;
            auto& yLocal = (i % 2 == 0) ? yLocalPing : yLocalPong;
            auto& zLocal = (i % 2 == 0) ? zLocalPing : zLocalPong;

            WaitFlag<HardEvent::MTE3_MTE2>(eventID);

            DataCopy(xLocal, xGm[i * tileLength], tileLength);
            DataCopy(yLocal, yGm[i * tileLength], tileLength);

            SetFlag<HardEvent::MTE2_V>(eventID);
            WaitFlag<HardEvent::MTE2_V>(eventID);

            Add(zLocal, xLocal, yLocal, tileLength);

            SetFlag<HardEvent::V_MTE3>(eventID);
            WaitFlag<HardEvent::V_MTE3>(eventID);

            DataCopy(zGm[i * tileLength], zLocal, tileLength);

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