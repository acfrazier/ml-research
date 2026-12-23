manifest {
    apiVersion = 2,
    name = "Selective Bank Ledger",
    version = "1.0",
    author = "TreasuryLab",
    description = "Audit key bank balances and deposit specific resource items only.",
    category = "Banking",
    tags = { "banking", "audit", "ledger" },
    settings = {
        depositOre = { type = "boolean", default = true, label = "Deposit Iron ore" },
        depositLogs = { type = "boolean", default = true, label = "Deposit Logs" },
    },
    capabilities = {},
}

local coinsCount = 0
local bonesCount = 0
local logsCount = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local opened = api.bank.openNearest()
        if opened.status ~= "done" then
            api.stop("Bank unavailable: " .. opened.status)
        end
        coinsCount = api.bank.count("Coins") or 0
        bonesCount = api.bank.count("Bones") or 0
        logsCount = api.bank.count("Logs") or 0
        if api.settings.bool("depositOre", true) and api.inventory.count("Iron ore") > 0 then
            api.bank.deposit("Iron ore")
        end
        if api.settings.bool("depositLogs", true) and api.inventory.count("Logs") > 0 then
            api.bank.deposit("Logs")
        end
        api.wait()
        api.bank.closeNow()
        api.log("Audit complete; free slots:", api.inventory.free())
        api.stop("Ledger audit complete")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(14, 24, 20, 0.8)"
        ctx:fillRect(8, 8, 224, 62)
        ctx.fillStyle = "#ffd766"
        ctx.font = "12px sans-serif"
        ctx:fillText("Bank Ledger", 16, 24)
        ctx.fillStyle = "#e6f2ec"
        ctx:fillText(string.format("Coins: %d  Bones: %d", coinsCount, bonesCount), 16, 42)
        ctx:fillText(string.format("Logs: %d", logsCount), 16, 58)
    end,
}
