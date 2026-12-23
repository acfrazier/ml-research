manifest {
    apiVersion = 2,
    name = "Woodcutting Quota Planner",
    version = "1.0.0",
    author = "l2-skiller",
    description = "Clears backpack space, verifies axe plan, and runs banked Woodcutting to quota.",
    category = "Strategist",
    tags = { "l2", "woodcutting", "banking", "gathering" },
    settings = {
        targetWc = { type = "number", default = 70, min = 1, max = 99, label = "Target Woodcutting" },
        minFreeSlots = { type = "number", default = 18, min = 4, max = 27, label = "Minimum free slots" },
    },
    capabilities = {},
}

local phase = "INIT"
local wcLevel = 0
local deposited = 0

return {
    tick = function(api: Api)
        local st = api.stat("Woodcutting")
        wcLevel = if st ~= nil then st.base else 0
        if wcLevel >= api.settings.num("targetWc", 70) then
            phase = "GOAL_MET"
            api.stop("Woodcutting goal already met")
        end

        if api.inventory.free() < api.settings.num("minFreeSlots", 18) then
            phase = "BANK_CLEAR"
            local opened = api.bank.openNearest()
            if opened.status ~= "done" then
                api.stop("Bank open failed: " .. opened.status)
            end
            api.bank.depositAll()
            api.bank.close()
        end

        phase = "CHECK_AXE"
        local plan = api.can_acquire("Rune axe", 1, { method = "auto" })
        if not plan.ok then
            api.log("Rune axe unavailable, relying on Gatherer buyTools:", plan.reason or plan.status)
        end

        phase = "CHOP"
        local out = api.gather.run({
            skill = "Woodcutting",
            woodcuttingResources = { "Oak", "Willow", "Yew" },
            targetPreference = "Best tier",
            disposition = "Bank",
            bank = "Nearest",
            buyTools = true,
        })
        if out.kind == "done" and out.value ~= nil and out.value.counts ~= nil then
            deposited += out.value.counts.deposited
        end
        phase = "DONE"
        api.stop("Woodcutting session finished, deposited=" .. tostring(deposited))
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(10, 20, 15, 0.88)"
        ctx:fillRect(10, 10, 240, 68)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#4ade80"
        ctx:fillText("WC Quota Planner | " .. phase, 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("WC L%d | Deposited: %d", wcLevel, deposited), 18, 50)
    end,
    onStop = function(reason: string)
        api.log("WC Planner stopped:", reason, "deposited=" .. tostring(deposited))
    end,
}
