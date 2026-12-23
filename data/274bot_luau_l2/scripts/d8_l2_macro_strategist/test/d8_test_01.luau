manifest {
    apiVersion = 2,
    name = "Fresh-Start Gathering Bootstrapper",
    version = "1.0.0",
    author = "starter-l2",
    description = "Finds the lowest gathering skill, frees bag space, checks feasibility, and trains it.",
    category = "Strategist",
    tags = { "l2", "bootstrap", "gathering", "banking" },
    settings = {
        targetCap = { type = "number", default = 68, min = 5, max = 99, label = "Gathering target level" },
        minBagFree = { type = "number", default = 16, min = 4, max = 26, label = "Min free bag slots" },
    },
    capabilities = {},
}

local phase = "EVAL_SKILLS"
local targetSkill = "Mining"
local weakestLvl = 99
local totalYield = 0

return {
    tick = function(api: Api)
        local cap = api.settings.num("targetCap", 68)
        weakestLvl = 999
        for _, sk in ipairs({ "Mining", "Woodcutting", "Fishing" }) do
            local s = api.stat(sk)
            local lvl = if s ~= nil then s.base else 1
            if lvl < cap and lvl < weakestLvl then
                weakestLvl = lvl
                targetSkill = sk
            end
        end
        if weakestLvl >= cap then
            phase = "COMPLETE"
            api.stop("All gathering skills at or above " .. tostring(cap))
        end

        if api.inventory.free() < api.settings.num("minBagFree", 16) then
            phase = "BANK_CLEAR"
            local o = api.bank.openNearest()
            if o.status == "done" then
                api.bank.depositAll()
                api.bank.close()
            end
        end

        phase = "CHECK_PLAN"
        local p = api.can_acquire("Lobster", 4, { method = "auto" })
        api.log("Bootstrap skill:", targetSkill, "L" .. tostring(weakestLvl), "planOk=" .. tostring(p.ok))

        phase = "GATHER"
        local out = api.gather.run({
            skill = targetSkill :: ("Mining" | "Woodcutting" | "Fishing"),
            disposition = "Bank",
            bank = "Nearest",
            buyTools = true,
        })
        if out.kind == "done" and out.value ~= nil and out.value.counts ~= nil then
            totalYield += out.value.counts.yielded
        end
        phase = "DONE"
        api.stop("Bootstrapped " .. targetSkill .. " yield=" .. tostring(totalYield))
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)"
        ctx:fillRect(10, 10, 246, 70)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#4ade80"
        ctx:fillText("Gather Bootstrap [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Skill:%s (L%d) | Yield:%d", targetSkill, weakestLvl, totalYield), 18, 52)
    end,
    onStop = function(reason: string)
        api.log("Bootstrapper stopped:", reason, "skill=" .. targetSkill, "yield=" .. tostring(totalYield))
    end,
}
