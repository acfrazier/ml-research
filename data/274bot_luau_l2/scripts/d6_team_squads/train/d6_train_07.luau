--!nonstrict
manifest {
    apiVersion = 2,
    name = "Leader-Gated Staging Gate",
    version = "1.0.0",
    author = "274bot",
    description = "Stages a four-account team with leader-latched go/abort signals and active-member verification.",
    category = "Team",
    tags = { "team", "staging", "latch", "abort" },
    settings = {
        abortNow = { type = "boolean", default = false, label = "Trigger team abort" },
    },
    capabilities = {},
}

local SQUAD = { "alice", "bob", "carol", "dave" }
local STAGE_TILE = { x = 3224, z = 3217, level = 0 }

return {
    tick = function(api: Api)
        if not api.team.join(SQUAD) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("no squad state")
        end

        if api.team.get("abort", "team") == true then
            api.stop("aborted by team signal")
        end

        local moved = api.walk.to(STAGE_TILE.x, STAGE_TILE.z, STAGE_TILE.level)
        if moved.failed then
            api.stop("failed to reach staging tile")
        end
        api.team.signal("stage", "staged", { scope = "member" })
        api.wait()

        if st.isLeader then
            local allActive = true
            for _, m in ipairs(st.members) do
                if m.state ~= "active" then
                    allActive = false
                end
            end

            if api.settings.bool("abortNow", false) then
                api.team.signal("abort", true, { scope = "team", latch = true })
            elseif allActive then
                api.team.signal("go", true, { scope = "team", latch = true })
            end
            api.wait()
        end

        api.log("staging complete", "role=" .. tostring(st.role), "leader=" .. tostring(st.leader))
        api.team.signal("stage", nil)
        api.wait()
        api.stop("staging gate passed")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
