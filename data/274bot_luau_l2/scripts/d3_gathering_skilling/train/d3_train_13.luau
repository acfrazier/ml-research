manifest {
    apiVersion = 2,
    name = "Adaptive Woodcutting Ladder",
    version = "1.2",
    author = "SkillProgression",
    description = "Pick tree tier from current Woodcutting level and run an Auto gather session.",
    category = "Gathering",
    tags = { "woodcutting", "progression", "auto" },
    settings = {
        mode = {
            type = "string",
            default = "Bank",
            options = { "Bank", "Power" },
            label = "Drop or bank",
        },
        bank = {
            type = "string",
            default = "Nearest",
            optionsFrom = "named-banks",
            label = "Target bank",
            showIf = { key = "mode", anyOf = { "Bank" } },
        },
        allowTeleports = { type = "boolean", default = true, label = "Allow teleports" },
    },
    capabilities = {},
}

local function pickTrees(level: number): { string }
    if level >= 60 then
        return { "yew" }
    elseif level >= 30 then
        return { "willow" }
    elseif level >= 15 then
        return { "oak" }
    end
    return { "normal" }
end

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local wc = api.stat("woodcutting")
        local baseLvl = if wc ~= nil then wc.base else 1
        local trees = pickTrees(baseLvl)
        local mode = api.settings.str("mode", "Bank")
        api.log("WC base level:", baseLvl, "selected tier:", trees[1])
        local outcome = api.gather.run({
            skill = "Woodcutting",
            woodcuttingResources = trees,
            targetPreference = "Best tier",
            tickMethod = "Off",
            location = "Auto",
            radius = 16,
            disposition = mode,
            bank = if mode == "Bank" then api.settings.str("bank", "Nearest") else "Nearest",
            buyTools = true,
            allowTeleports = api.settings.bool("allowTeleports", true),
            deathPolicy = "Recover",
            maxDeaths = 2,
        })
        if outcome.kind ~= "done" or outcome.value == nil then
            api.stop("Gatherer refused/aborted: " .. outcome.kind)
        end
        local ended = outcome.value
        if ended["end"] == "blocked" and ended.failure ~= nil then
            api.log("Blocked:", ended.failure.code, ended.failure.message)
            api.stop("Blocked: " .. ended.failure.code)
        end
        local xp = if ended.counts ~= nil then ended.counts.xp else 0
        api.stop(string.format("Ladder ended (%s) xp=%d", ended["end"], xp))
    end,
}
