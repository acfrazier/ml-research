manifest {
    apiVersion = 2,
    name = "Ironman Gather-Smelt-Supply Planner",
    version = "1.0.0",
    author = "ironman-l2",
    description = "Balances Iron ore mining and Iron bar crafting supply targets for Ironman progression.",
    category = "Strategist",
    tags = { "l2", "ironman", "mining", "smithing" },
    settings = {
        barQuota = { type = "number", default = 150, min = 10, max = 2000, label = "Bank Iron bar quota" },
        oreBatch = { type = "number", default = 14, min = 1, max = 28, label = "Ore batch size" },
    },
    capabilities = {},
}

local phase = "AUDIT"
local miningLvl = 0
local smithingLvl = 0
local bankBars = 0
local oreHeld = 0
local mined = 0

return {
    tick = function(api: Api)
        local mn = api.stat("Mining")
        local sm = api.stat("Smithing")
        miningLvl = if mn ~= nil then mn.base else 0
        smithingLvl = if sm ~= nil then sm.base else 0
        oreHeld = api.inventory.count("Iron ore")
        bankBars = api.bank.count("Iron bar") or 0

        local quota = api.settings.num("barQuota", 150)
        if bankBars >= quota then
            phase = "QUOTA_MET"
            api.stop("Iron bar quota already satisfied")
        end

        phase = "PLAN"
        local craftCheck = api.can_acquire("Iron bar", 10, { method = "craft" })
        if craftCheck.ok then
            phase = "SMELT"
            local r = api.acquire("Iron bar", 10, { method = "craft" })
            api.log("Smelt acquisition:", r.status, "held=" .. tostring(r.held))
        end

        phase = "MINE_ORE"
        local g = api.gather.run({
            skill = "Mining",
            miningResources = { "Iron" },
            disposition = "Bank",
            bank = "Nearest",
            buyTools = true,
        })
        if g.kind == "done" and g.value ~= nil and g.value.counts ~= nil then
            mined += g.value.counts.yielded
        end
        phase = "CYCLE_END"
        api.stop("Ironman pipeline cycle done")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(22, 18, 16, 0.9)"
        ctx:fillRect(10, 10, 266, 78)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#fdba74"
        ctx:fillText("Ironman Pipeline [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Min:%d Smi:%d | Bars:%d | Ore:%d", miningLvl, smithingLvl, bankBars, oreHeld), 18, 50)
        ctx:fillText("Mined this cycle: " .. tostring(mined), 18, 68)
    end,
    onStop = function(reason: string)
        api.log("Ironman Planner stopped:", reason, "mined=" .. tostring(mined), "bars=" .. tostring(bankBars))
    end,
}
