manifest {
    apiVersion = 2,
    name = "Dragon Slayer Prerequisite Planner",
    version = "1.0.0",
    author = "l2-quester",
    description = "Audits Dragon Slayer prerequisites, procures food, and trains deficient prep skills.",
    category = "Strategist",
    tags = { "l2", "dragon-slayer", "quests", "macro" },
    settings = {
        minMining = { type = "number", default = 68, min = 1, max = 99, label = "Prep Mining goal" },
        sharkGoal = { type = "number", default = 8, min = 1, max = 20, label = "Shark food buffer" },
    },
    capabilities = {},
}

local phase = "QUEST_AUDIT"
local questState = "unknown"
local miningLvl = 0
local sharksHeld = 0

return {
    tick = function(api: Api)
        local qs = api.questStatus("Dragon Slayer")
        questState = if qs.ok and qs.status ~= nil then qs.status else "unknown"
        if questState == "complete" then
            phase = "COMPLETE"
            api.stop("Dragon Slayer already complete")
        end

        local qp = api.questProgress("Dragon Slayer")
        if qp.kind == "done" and qp.value ~= nil and qp.value.row ~= nil then
            questState = qp.value.row.colour
        end

        phase = "SUPPLY_PLAN"
        sharksHeld = api.inventory.count("Shark")
        local sharkNeed = math.max(0, api.settings.num("sharkGoal", 8) - sharksHeld)
        if sharkNeed > 0 then
            local feasible = api.can_acquire("Shark", sharkNeed, { method = "bank" })
            if feasible.ok then
                phase = "ACQUIRE_FOOD"
                local acq = api.acquire("Shark", sharkNeed, { method = "bank" })
                sharksHeld = acq.held
            end
        end

        local mn = api.stat("Mining")
        miningLvl = if mn ~= nil then mn.base else 0
        if miningLvl < api.settings.num("minMining", 68) then
            phase = "TRAIN_MINING"
            api.gather.run({ skill = "Mining", disposition = "Bank", bank = "Nearest" })
        else
            phase = "COMBAT_WARMUP"
            api.combat.fight({ target = { npc = "Lesser demon" }, food = true, prayer = true, budgetTicks = 60 })
        end

        phase = "PREP_DONE"
        api.stop("Dragon Slayer prep cycle finished")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(24, 16, 20, 0.9)"
        ctx:fillRect(10, 10, 272, 80)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#fb923c"
        ctx:fillText("Dragon Slayer Strategist [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#f8fafc"
        ctx:fillText("Quest: " .. questState .. " | Mining: L" .. tostring(miningLvl), 18, 48)
        ctx:fillText("Sharks ready: " .. tostring(sharksHeld), 18, 68)
    end,
    onStop = function(reason: string)
        api.log("Dragon Slayer Planner stopped:", reason, "phase=" .. phase, "sharks=" .. tostring(sharksHeld))
    end,
}
